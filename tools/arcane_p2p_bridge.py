#!/usr/bin/env python3
"""Arcane over ninja-p2p bridge (Phase 1 request routing).

Provider mode exposes a loopback-only Arcane HTTP server over ninja-p2p direct
messages; client proxy mode exposes a loopback-only OpenAI-compatible HTTP
endpoint that routes requests to allowlisted, capability-matched peers.

Pure standard library. Prompts, completions, tokens, and room credentials are
never written to application logs. Room credentials are passed via environment.
The CLI's dm and respond commands take serialized envelopes as arguments.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import http.server
import inspect
import ipaddress
import json
import logging
import math
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "NinjaP2PError",
    "NinjaP2PTransport",
    "SubprocessNinjaP2PTransport",
    "LoopbackTarget",
    "validate_loopback_arcane_url",
    "validate_forward_path",
    "validate_method_for_path",
    "parse_env_file",
    "select_peer",
    "ProviderBridge",
    "ProxyBridge",
    "ProxyHTTPServer",
    "ALLOWED_FORWARD_PATHS",
    "CAP_PROTOCOL_V1",
    "PRIVACY_WARNING",
    "RELAY_WARNING",
    "validate_capability_v1",
    "build_capability_v1",
    "crc32c",
    "BIN_HEADER_STRUCT",
    "BIN_MAGIC",
    "BIN_VERSION",
    "LANE_CTRL",
    "LANE_BIN",
    "BinFrame",
    "BinFrameError",
    "pack_bin_frame",
    "unpack_bin_frame",
    "TwoLaneTCPServer",
    "TwoLaneTCPClient",
    "extract_prefix_key",
    "select_peer_hrw",
    "hrw_score",
    "FirstTokenLatch",
    "execute_with_latch",
]

LOGGER = logging.getLogger("arcane_p2p_bridge")

CAP_PROTOCOL_V1 = "arcane-cap-v1"
PRIVACY_WARNING = (
    "PRIVACY WARNING: WebRTC/TLS encrypts links in transit only; executing provider peers "
    "and any terminating relay can read and retain plaintext prompts, activations, and outputs."
)
RELAY_WARNING = (
    "RELAY WARNING: Naive split-layer / prefix-sticky routing is NOT encrypted inference; "
    "any executing peer or relay in the path can inspect plaintext prompts, activations, and outputs."
)
CAP_KV_DTYPES = frozenset({"bf16", "fp16", "fp32", "q8_0", "fp8", "fp4"})
CAP_LANES = frozenset({"idle", "busy", "draining"})
CAP_TRANSPORT_MODES = frozenset({"direct", "relay"})
CAP_TRUST_TIERS = frozenset({0, 1, 2})

LANE_CTRL = 1
LANE_BIN = 2
BIN_MAGIC = b"ABIN"
BIN_VERSION = 1
BIN_HEADER_STRUCT = struct.Struct("<4sHHQIIII")
CRC32C_POLY = 0x82F63B78

DEFAULT_MAX_BODY_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_FRAME_BYTES = 48000
DEFAULT_MAX_INFLIGHT = 4

# Path -> allowed HTTP methods (exact match only).
PATH_METHODS: dict[str, frozenset[str]] = {
    "/v1/models": frozenset({"GET"}),
    "/v1/chat/completions": frozenset({"POST"}),
    "/v1/messages": frozenset({"POST"}),
    "/v1/responses": frozenset({"POST"}),
    "/health": frozenset({"GET"}),
}
ALLOWED_FORWARD_PATHS = frozenset(PATH_METHODS)

# Response/request headers safe to forward across the bridge. Authorization is
# deliberately excluded: only --api-token-env may set it on the local hop.
SAFE_HEADER_NAMES = frozenset({"content-type", "x-request-id"})
SAFE_HEADER_PREFIXES = ("x-arcane-",)
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "host",
        "set-cookie",
        "authorization",
        "cookie",
    }
)

# RFC 2.3 / 2.2 error categories and local bridge admission categories.
ERR_INVALID = "invalid"
ERR_UNAUTHENTICATED = "unauthenticated"
ERR_NOT_STARTED = "not_started"
ERR_CAPACITY = "capacity"
ERR_MODEL_MISMATCH = "model_mismatch"
ERR_DEADLINE = "deadline"
ERR_CANCELLED = "cancelled"
ERR_WORKER_FAILED = "worker_failed"
ERR_TRANSPORT = "transport_error"

# Explicit pre-execution failure categories eligible for pre-token failover.
KNOWN_ERROR_CATEGORIES = frozenset({
    ERR_INVALID,
    ERR_UNAUTHENTICATED,
    ERR_NOT_STARTED,
    ERR_CAPACITY,
    ERR_MODEL_MISMATCH,
    ERR_DEADLINE,
    ERR_CANCELLED,
    ERR_WORKER_FAILED,
    ERR_TRANSPORT,
})
PRETOKEN_RETRYABLE_CATEGORIES = frozenset({ERR_NOT_STARTED, ERR_CAPACITY, ERR_TRANSPORT})
PRETOKEN_502_RETRYABLE_CATEGORIES = frozenset({ERR_NOT_STARTED, ERR_TRANSPORT})
PRETOKEN_503_RETRYABLE_CATEGORIES = frozenset({ERR_NOT_STARTED, ERR_CAPACITY})
MAX_TRACKED_STREAMS = 4096

LOCAL_PATH_MARKERS = tuple(
    ("/", part, "/") for part in ("home", "mnt", "media", "users", "root")
)
_PATH_RE = re.compile(
    "(?i)(?:"
    + "|".join(re.escape("".join(m)) for m in LOCAL_PATH_MARKERS)
    + "|"
    + re.escape("c:" + chr(92) + "users" + chr(92))
    + r")[^\s\"'<>)\]}]*"
)
_REQ_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_MODEL_ID_RE = re.compile(r"^[^\x00-\x1f\x7f]{1,256}$")
MAX_CHUNK_TOTAL = 4096
MAX_TRACKED_BYTES_PER_REQ = 32 * 1024 * 1024


def _redact_paths(text: str) -> str:
    """Remove local filesystem prefixes from any string before logging/emitting."""
    return _PATH_RE.sub("<redacted-path>", text)


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant rejected: {value}")


def strict_json_loads(raw: str | bytes) -> Any:
    """Parse JSON rejecting NaN/Infinity/-Infinity."""
    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("out-of-range JSON number")
        return number

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        return json.loads(raw, parse_constant=_reject_constant, parse_float=finite_float)
    except RecursionError:
        raise ValueError("JSON nesting limit exceeded") from None


def strict_json_dumps(obj: Any, *, compact: bool = True) -> str:
    """Serialize JSON rejecting NaN/Infinity."""
    if compact:
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


class NinjaP2PError(RuntimeError):
    """Transport-level failure (never carries credentials or prompt bodies)."""

    def __init__(self, message: str = "", category: str | None = None) -> None:
        super().__init__(message)
        if category is None:
            self.category = ERR_TRANSPORT
        elif isinstance(category, str) and category in KNOWN_ERROR_CATEGORIES:
            self.category = category
        else:
            self.category = ERR_WORKER_FAILED


class BinFrameError(NinjaP2PError, ValueError):
    """Binary framing, header, CRC32C, or sequence validation failure (fail closed)."""

    def __init__(self, message: str = "", category: str | None = None) -> None:
        super().__init__(message, category=category or ERR_WORKER_FAILED)


class _InboxError:
    """Internal queue sentinel carrying a protocol error to blocked receivers."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc


def _call_with_supported_args(fn: Any, *candidates: tuple[Any, ...]) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*candidates[0])
    for args in candidates:
        try:
            sig.bind(*args)
        except TypeError:
            continue
        return fn(*args)
    return fn(*candidates[0])


# ---------------------------------------------------------------------------
# SSRF guard and path/header validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopbackTarget:
    scheme: str
    host: str  # literal 127.0.0.1 or ::1 (never hostname at dial time)
    port: int
    base_path: str = ""

    @property
    def authority(self) -> str:
        host_part = f"[{self.host}]" if ":" in self.host else self.host
        return f"{host_part}:{self.port}"

    def connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            ctx = ssl.create_default_context()
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout, context=ctx)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)


def _is_strict_loopback_ip(ip_text: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_text)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None or ip.sixtofour is not None:
            return False
        return ip == ipaddress.IPv6Address("::1")
    return ip == ipaddress.IPv4Address("127.0.0.1")


def _resolve_loopback_literal(host: str, port: int) -> str:
    """Return a literal loopback IP after verifying the host resolves only to loopback."""
    if _is_strict_loopback_ip(host):
        ip = ipaddress.ip_address(host)
        return str(ip)
    if host.lower() != "localhost":
        raise ValueError("host must be 127.0.0.1, ::1, or localhost resolving strictly to loopback")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("localhost resolution failed") from exc
    if not infos:
        raise ValueError("localhost resolved to zero addresses")
    resolved: list[str] = []
    for info in infos:
        addr = str(info[4][0])
        # Strip IPv6 scope id if any before checking.
        bare = addr.split("%", 1)[0]
        if not _is_strict_loopback_ip(bare):
            raise ValueError("localhost resolved to a non-loopback address")
        canonical = str(ipaddress.ip_address(bare))
        if canonical not in resolved:
            resolved.append(canonical)
    if "127.0.0.1" in resolved:
        return "127.0.0.1"
    if "::1" in resolved:
        return "::1"
    raise ValueError("localhost did not resolve to 127.0.0.1 or ::1")


def validate_loopback_arcane_url(url: str) -> LoopbackTarget:
    """Validate an Arcane base URL and return a target that dials a literal loopback IP.

    Rejects non-http(s) schemes, userinfo, query strings, fragments, non-loopback
    hosts, IPv6-mapped IPv4, wildcard addresses, and localhost names resolving to
    any non-loopback address.
    """
    if not isinstance(url, str) or not url or url != url.strip():
        raise ValueError("url must be a non-empty string without surrounding whitespace")
    if any(ord(ch) < 32 or ch in " \t\r\n\\" for ch in url):
        raise ValueError("url contains control, whitespace, or backslash characters")
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise ValueError("invalid url syntax") from exc

    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("scheme must be http or https")

    netloc = parts.netloc
    if "@" in netloc or parts.username is not None or parts.password is not None:
        raise ValueError("userinfo is not allowed in --arcane-url")
    if parts.query or "?" in url:
        raise ValueError("query string is not allowed in --arcane-url")
    if parts.fragment or "#" in url:
        raise ValueError("fragment is not allowed in --arcane-url")

    try:
        raw_host = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise ValueError("invalid host or port in url") from exc
    if not raw_host:
        raise ValueError("url must include a host")
    if not re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]+)?", netloc.lower()):
        raise ValueError("invalid loopback authority")
    if port is None:
        port = 443 if scheme == "https" else 80
    if port <= 0 or port > 65535:
        raise ValueError("port must be in 1..65535")

    if parts.path not in ("", "/"):
        raise ValueError("Arcane URL must be an origin without a path prefix")
    literal_ip = _resolve_loopback_literal(raw_host.lower(), port)
    return LoopbackTarget(scheme=scheme, host=literal_ip, port=port)


def validate_loopback_bind(listen_spec: str) -> tuple[str, int]:
    """Validate a --listen host:port bind spec and return a literal loopback bind tuple."""
    if not isinstance(listen_spec, str) or not listen_spec:
        raise ValueError("--listen must be HOST:PORT")
    text = listen_spec.strip()
    if text.startswith("["):
        close = text.find("]")
        if close < 0:
            raise ValueError("invalid bracketed IPv6 listen address")
        host = text[1:close]
        rest = text[close + 1 :]
        if not rest.startswith(":"):
            raise ValueError("listen address must be HOST:PORT")
        port_s = rest[1:]
    else:
        if ":" not in text or text.count(":") > 1:
            raise ValueError("IPv6 listen addresses must be written as [::1]:PORT")
        host, port_s = text.rsplit(":", 1)
    try:
        port = int(port_s)
    except ValueError as exc:
        raise ValueError("invalid listen port") from exc
    if port < 0 or port > 65535:
        raise ValueError("listen port must be in 0..65535")
    return _resolve_loopback_literal(host.lower(), port), port


def validate_forward_path(path: str) -> str:
    """Allow only the five exact Arcane forwarding paths (no query, encoding, traversal)."""
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty string")
    if len(path) > 128 or any(ch in path for ch in ("?", "#", "%", "\\", "..", "\x00")):
        raise ValueError("path contains disallowed characters")
    if path not in ALLOWED_FORWARD_PATHS:
        raise ValueError("path is not in the forwarding allowlist")
    return path


def validate_method_for_path(method: str, path: str) -> str:
    if not isinstance(method, str):
        raise ValueError("method must be a string")
    m = method
    allowed = PATH_METHODS[validate_forward_path(path)]
    if m not in allowed:
        raise ValueError("method not allowed for path")
    return m


def filter_safe_headers(headers: Mapping[str, Any] | Iterable[tuple[str, Any]] | None) -> dict[str, str]:
    """Allowlist content-type, x-request-id, x-arcane-*; drop hop-by-hop, cookies, auth, CRLF."""
    if not headers:
        return {}
    items = list(headers.items() if isinstance(headers, Mapping) else headers)
    blocked = set(HOP_BY_HOP_HEADERS)
    for key, value in items:
        if isinstance(key, str) and key.lower() == "connection" and isinstance(value, str):
            blocked.update(name.strip().lower() for name in value.split(","))
    out: dict[str, str] = {}
    for key, value in items:
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            continue
        lk = key.lower()
        if lk in blocked or (lk not in SAFE_HEADER_NAMES and not lk.startswith(SAFE_HEADER_PREFIXES)):
            continue
        if len(value) > 1024 or not re.fullmatch(r"[\t\x20-\x7e\x80-\xff]*", value):
            continue
        out[lk] = value.strip()
    return out


# ---------------------------------------------------------------------------
# Environment file parsing (no password on argv, no global os.environ mutation)
# ---------------------------------------------------------------------------

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_env_file(path: str) -> dict[str, str]:
    """Parse a simple KEY=VALUE env file. Never executes shell syntax or logs values."""
    fd = os.open(path, os.O_RDONLY)
    try:
        st = os.fstat(fd)
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o077:
            msg = "env file has group/world permission bits set; restrict it to owner-only (chmod 600)"
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            LOGGER.warning(msg)
        with os.fdopen(fd, "r", encoding="utf-8", errors="strict") as fh:
            fd = -1
            text = fh.read(4 * 1024 * 1024)
    finally:
        if fd >= 0:
            os.close(fd)

    env: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.match(key):
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            quote = val[0]
            inner = val[1:-1]
            if quote == '"':
                inner = (
                    inner.replace("\\n", "\n")
                    .replace('\\"', '"')
                    .replace("\\\\", "\\")
                )
            val = inner
        else:
            # Strip trailing unquoted inline comments preceded by whitespace.
            for sep in (" #", "\t#"):
                idx = val.find(sep)
                if idx >= 0:
                    val = val[:idx].rstrip()
                    break
        env[key] = val
    return env


# ---------------------------------------------------------------------------
# Strict bounded TTL cache
# ---------------------------------------------------------------------------


class TTLCache:
    def __init__(self, max_items: int = 2048, ttl_s: float = 300.0) -> None:
        self.max_items = max(1, int(max_items))
        self.ttl_s = float(ttl_s)
        self._items: dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def _purge_locked(self, now: float) -> None:
        expired = [k for k, (ts, _) in self._items.items() if now - ts > self.ttl_s]
        for k in expired:
            del self._items[k]
        if len(self._items) > self.max_items:
            ordered = sorted(self._items.items(), key=lambda kv: kv[1][0])
            for k, _ in ordered[: len(self._items) - self.max_items]:
                del self._items[k]

    def get(self, key: Any, default: Any = None) -> Any:
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return default
            if now - entry[0] > self.ttl_s:
                del self._items[key]
                return default
            return entry[1]

    def set(self, key: Any, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self._items[key] = (now, value)
            self._purge_locked(now)

    def claim(self, key: Any) -> bool:
        """Atomically reject duplicates, including simultaneous deliveries."""
        with self._lock:
            now = time.monotonic()
            entry = self._items.get(key)
            if entry and now - entry[0] <= self.ttl_s:
                return False
            self._items[key] = (now, True)
            self._purge_locked(now)
            return True

    def pop(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            entry = self._items.pop(key, None)
            return default if entry is None or time.monotonic() - entry[0] > self.ttl_s else entry[1]

    def cleanup(self) -> None:
        with self._lock:
            self._purge_locked(time.monotonic())

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


# ---------------------------------------------------------------------------
# Pluggable ninja-p2p transport layer
# ---------------------------------------------------------------------------


class NinjaP2PTransport(ABC):
    """Minimal transport contract bridging Arcane envelopes over ninja-p2p."""

    peer_id: str

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def peers(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def set_status(self, status: str, detail: str = "", lane: str | None = None, gpu: str | None = None) -> None: ...

    @abstractmethod
    def read(self, take: int = 10) -> list[Any]: ...

    @abstractmethod
    def dm(self, target: str, text: Any) -> None: ...

    @abstractmethod
    def respond(self, target: str, request_id: str, result: Any) -> None: ...

    def list_peers(self) -> list[dict[str, Any]]:
        return self.peers()


def _default_ephemeral_state_dir(prefix: str) -> str:
    """Create a private (0700) ephemeral state dir, preferring RAM-backed /dev/shm on Linux."""
    shm = "/dev/shm"
    if sys.platform.startswith("linux") and os.path.isdir(shm) and os.access(shm, os.W_OK | os.X_OK):
        path = tempfile.mkdtemp(prefix=prefix, dir=shm)
    else:
        path = tempfile.mkdtemp(prefix=prefix)
    os.chmod(path, 0o700)
    return path


def _purge_archive_files(state_dir: str) -> int:
    """Unlink only regular non-symlink .json files directly inside state_dir/archive."""
    archive_dir = os.path.join(state_dir, "archive")
    if os.path.islink(archive_dir) or not os.path.isdir(archive_dir):
        return 0
    real_archive = os.path.realpath(archive_dir)
    removed = 0
    try:
        with os.scandir(archive_dir) as entries:
            for entry in entries:
                try:
                    if not entry.name.endswith(".json") or not entry.is_file(follow_symlinks=False):
                        continue
                    real_entry = os.path.realpath(entry.path)
                    if os.path.commonpath([real_archive, real_entry]) != real_archive:
                        continue
                    os.unlink(entry.path)
                    removed += 1
                except OSError:
                    continue
    except OSError:
        return removed
    return removed


class SubprocessNinjaP2PTransport(NinjaP2PTransport):
    """Invoke the real ninja-p2p CLI in an isolated per-bridge state directory.

    NINJA_ROOM and NINJA_PASSWORD are supplied exclusively via the child process
    environment dict, never on argv. All follow-up commands target this bridge's
    dedicated --state-dir so they never touch another sidecar (e.g. the live room
    production fleet).
    """

    def __init__(
        self,
        peer_id: str,
        *,
        ninja_p2p_bin: str = "ninja-p2p",
        state_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        room: str | None = None,
        password: str | None = None,
        timeout_s: float = 30.0,
        zero_archive: bool = True,
    ) -> None:
        self.peer_id = peer_id
        self.ninja_p2p_bin = ninja_p2p_bin
        self.timeout_s = float(timeout_s)
        self.zero_archive = bool(zero_archive)
        self._owns_state_dir = state_dir is None
        uid = getattr(os, "getuid", lambda: 0)()
        if state_dir is None:
            self.state_dir = os.path.abspath(_default_ephemeral_state_dir(f"arcane-p2p-{uid}-"))
        else:
            # abspath("") would target the working directory for chmod and archive purging.
            if not state_dir:
                raise ValueError("--state-dir must not be empty")
            self.state_dir = os.path.abspath(state_dir)
            os.makedirs(self.state_dir, mode=0o700, exist_ok=True)
            try:
                os.chmod(self.state_dir, 0o700)
            except OSError:
                pass

        child_env = dict(os.environ)
        if env:
            child_env.update({str(k): str(v) for k, v in env.items()})
        child_env.pop("NODE_OPTIONS", None)
        if room:
            child_env["NINJA_ROOM"] = room
        if password:
            child_env["NINJA_PASSWORD"] = password
        child_env["NINJA_STATE_DIR"] = self.state_dir
        child_env["NINJA_ID"] = peer_id
        self._env = child_env

    def _run(self, args: list[str], *, timeout: float | None = None, check: bool = True) -> str:
        # Every command is bound to our isolated state dir and identity.
        full_args = [self.ninja_p2p_bin, *args, "--id", self.peer_id, "--state-dir", self.state_dir]
        try:
            proc = subprocess.run(
                full_args,
                env=self._env,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout if timeout is not None else self.timeout_s,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            raise NinjaP2PError(f"ninja-p2p {args[0]} timed out", category=ERR_DEADLINE) from None
        except OSError as exc:
            raise NinjaP2PError(f"ninja-p2p {args[0]} could not be executed") from exc
        if check and proc.returncode != 0:
            # Deliberately omit stderr: ninja-p2p stderr can contain local paths or queued text.
            raise NinjaP2PError(f"ninja-p2p {args[0]} exited with code {proc.returncode}")
        return proc.stdout

    def start(self) -> None:
        self._run(["start"], timeout=self.timeout_s)

    def stop(self) -> None:
        try:
            self._run(["stop"], timeout=15.0)
        except NinjaP2PError:
            LOGGER.warning("ninja-p2p stop reported an error during shutdown")
        finally:
            if self.zero_archive:
                _purge_archive_files(self.state_dir)
            if self._owns_state_dir:
                shutil.rmtree(self.state_dir, ignore_errors=True)

    def has_pending_inbox(self) -> bool | None:
        inbox_dir = os.path.join(self.state_dir, "inbox")
        if os.path.islink(inbox_dir) or not os.path.isdir(inbox_dir):
            return None
        try:
            with os.scandir(inbox_dir) as entries:
                for entry in entries:
                    try:
                        if entry.name.endswith(".json") and not entry.is_symlink():
                            return True
                    except OSError:
                        continue
        except OSError:
            return None
        return False

    def peers(self) -> list[dict[str, Any]]:
        out = self._run(["peers", "--json"])
        try:
            data = strict_json_loads(out)
        except (ValueError, json.JSONDecodeError) as exc:
            raise NinjaP2PError("ninja-p2p peers --json returned invalid JSON") from exc
        if isinstance(data, dict):
            plist = data.get("peers", [])
            return [p for p in plist if isinstance(p, dict)] if isinstance(plist, list) else []
        if isinstance(data, list):
            return [p for p in data if isinstance(p, dict)]
        return []

    def set_status(self, status: str, detail: str = "", lane: str | None = None, gpu: str | None = None) -> None:
        args = ["set-status", status]
        if detail:
            args.append(detail)
        if lane:
            args.extend(["--lane", lane])
        if gpu:
            args.extend(["--gpu", gpu])
        self._run(args)

    def read(self, take: int = 10) -> list[Any]:
        try:
            out = self._run(["read", "--take", str(max(1, int(take)))])
            if not out.strip():
                return []
            try:
                data = strict_json_loads(out)
            except (ValueError, json.JSONDecodeError) as exc:
                raise NinjaP2PError("ninja-p2p read returned invalid JSON") from exc
            if isinstance(data, dict):
                msgs = data.get("messages", [])
                return list(msgs) if isinstance(msgs, list) else []
            if isinstance(data, list):
                return data
            return []
        finally:
            if self.zero_archive:
                _purge_archive_files(self.state_dir)

    def dm(self, target: str, text: Any) -> None:
        payload = text if isinstance(text, str) else strict_json_dumps(text)
        self._run(["dm", target, payload], timeout=self.timeout_s)

    def respond(self, target: str, request_id: str, result: Any) -> None:
        payload = result if isinstance(result, str) else strict_json_dumps(result)
        self._run(["respond", target, str(request_id), payload], timeout=self.timeout_s)


# ---------------------------------------------------------------------------
# Envelope framing, chunking, and extraction
# ---------------------------------------------------------------------------

KIND_REQ = "arcane_infer_req"
KIND_RESP = "arcane_infer_resp"
KIND_CHUNK = "arcane_chunk"
KNOWN_KINDS = frozenset({KIND_REQ, KIND_RESP, KIND_CHUNK})


def _valid_req_id(value: Any) -> str | None:
    return value if isinstance(value, str) and _REQ_ID_RE.fullmatch(value) and not value.startswith("-") else None


def _valid_frame(msg: Mapping[str, Any], limit: int) -> bool:
    if type(msg.get("v")) is not int or msg["v"] != 1:
        return False
    try:
        return len(strict_json_dumps(msg).encode("utf-8")) <= limit
    except (ValueError, TypeError, RecursionError):
        return False


def encode_envelope_frames(
    envelope: Mapping[str, Any], max_frame_bytes: int
) -> list[dict[str, Any]]:
    """Serialize an envelope into 1 or more frames each <= max_frame_bytes UTF-8 bytes.

    Frames stay comfortably below WebRTC's 64 KiB DataChannel limit. Chunk frames
    carry chunk_id, chunk_index, chunk_total and a slice of the serialized JSON.
    """
    if max_frame_bytes < 1024 or max_frame_bytes >= 65536:
        # Clamp misconfigured values into the safe DataChannel range.
        max_frame_bytes = min(max(max_frame_bytes, 1024), DEFAULT_MAX_FRAME_BYTES)
    raw = strict_json_dumps(dict(envelope)).encode("utf-8")
    if len(raw) <= max_frame_bytes:
        return [dict(envelope)]

    text = raw.decode("utf-8")
    chunk_id = secrets.token_hex(16)
    req_id = str(envelope.get("req_id", ""))
    slices: list[str] = []
    pos = 0
    initial_n = max(256, (max_frame_bytes - 1024) // 2)
    while pos < len(text):
        n = min(initial_n, len(text) - pos)
        while n > 1:
            piece = text[pos : pos + n]
            probe = {
                "v": 1,
                "kind": KIND_CHUNK,
                "chunk_id": chunk_id,
                "chunk_index": 0,
                "chunk_total": MAX_CHUNK_TOTAL,
                "req_id": req_id,
                "data": piece,
            }
            if len(strict_json_dumps(probe).encode("utf-8")) <= max_frame_bytes - 16:
                break
            n //= 2
        slices.append(text[pos : pos + n])
        pos += n
        if len(slices) > MAX_CHUNK_TOTAL:
            raise ValueError("envelope requires too many chunks")

    total = len(slices)
    return [
        {
            "v": 1,
            "kind": KIND_CHUNK,
            "chunk_id": chunk_id,
            "chunk_index": idx,
            "chunk_total": total,
            "req_id": req_id,
            "data": piece,
        }
        for idx, piece in enumerate(slices)
    ]


def _transport_read(transport: Any, take: int) -> list[Any]:
    try:
        return list(transport.read(take=take) or [])
    except TypeError:
        try:
            return list(transport.read(take) or [])
        except TypeError:
            return list(transport.read() or [])


class ChunkReassembler:
    """Bounded, TTL-cleaned reassembly of arcane_chunk frames."""

    def __init__(self, ttl_s: float = 30.0, max_groups: int = 128, max_bytes: int = MAX_TRACKED_BYTES_PER_REQ) -> None:
        self.ttl_s = ttl_s
        self.max_groups = max_groups
        self.max_bytes = max_bytes
        self._groups: dict[tuple[str, str, str], tuple[float, int, int, dict[int, str]]] = {}
        self.purge_count: int = 0
        self.reject_count: int = 0
        self._lock = threading.Lock()

    def _purge_locked(self, now: float) -> None:
        stale = [k for k, v in self._groups.items() if now - v[0] > self.ttl_s]
        for k in stale:
            del self._groups[k]
            self.purge_count += 1
        while len(self._groups) > self.max_groups:
            oldest = min(self._groups.items(), key=lambda kv: kv[1][0])[0]
            del self._groups[oldest]
            self.purge_count += 1

    def _note_reject(self) -> None:
        with self._lock:
            self.reject_count += 1

    def has_groups(self) -> bool:
        with self._lock:
            return bool(self._groups)

    def has_purges(self) -> bool:
        with self._lock:
            return self.purge_count > 0

    def has_rejections(self) -> bool:
        with self._lock:
            return self.reject_count > 0

    def add(self, sender_key: str, frame: Mapping[str, Any]) -> dict[str, Any] | None:
        chunk_id = frame.get("chunk_id")
        index = frame.get("chunk_index")
        total = frame.get("chunk_total")
        data = frame.get("data", frame.get("payload"))
        req_id = _valid_req_id(frame.get("req_id"))
        if req_id is None or not isinstance(chunk_id, str) or not (1 <= len(chunk_id) <= 128):
            self._note_reject()
            return None
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            self._note_reject()
            return None
        if not isinstance(total, int) or isinstance(total, bool) or total < 1 or total > MAX_CHUNK_TOTAL:
            self._note_reject()
            return None
        if index >= total or not isinstance(data, str):
            self._note_reject()
            return None
        try:
            piece_bytes = len(data.encode("utf-8"))
        except UnicodeError:
            self._note_reject()
            return None
        if piece_bytes > MAX_TRACKED_BYTES_PER_REQ:
            self._note_reject()
            return None

        now = time.monotonic()
        key = (sender_key, req_id, chunk_id)
        with self._lock:
            self._purge_locked(now)
            group = self._groups.get(key)
            if group is None:
                group = (now, total, 0, {})
            _, g_total, g_bytes, parts = group
            if g_total != total:
                self.reject_count += 1
                return None
            if index in parts:
                if parts[index] != data:
                    self.reject_count += 1
                return None  # duplicate chunk index: ignore safely
            g_bytes += piece_bytes
            # Account for all incomplete groups, not just this chunk_id.
            if sum(g[2] for g in self._groups.values()) + piece_bytes > self.max_bytes:
                self._groups.pop(key, None)
                self.purge_count += 1
                self.reject_count += 1
                return None
            parts[index] = data
            group = (now, g_total, g_bytes, parts)
            if len(parts) < total:
                self._groups[key] = group
                self._purge_locked(now)
                return None
            self._groups.pop(key, None)
            ordered = "".join(parts[i] for i in range(total))
            try:
                obj = strict_json_loads(ordered)
            except (ValueError, json.JSONDecodeError, RecursionError):
                self.reject_count += 1
                return None
            if isinstance(obj, dict) and obj.get("req_id") == req_id:
                return obj
            self.reject_count += 1
            return None

    def cleanup(self) -> None:
        with self._lock:
            self._purge_locked(time.monotonic())


def iter_envelope_items(raw_items: Iterable[Any]) -> Iterable[tuple[str | None, dict[str, Any], str | None]]:
    """Yield (sender_id, message_dict, msg_kind_hint) from raw ninja-p2p read entries.

    Handles native ninja envelopes (type/from/payload with chat text, command args,
    or command_response result), fake transport (sender, payload) tuples, and
    direct envelope dicts.
    """
    for item in raw_items:
        sender: str | None = None
        candidates: list[dict[str, Any]] = []
        msg_type: str | None = None

        if isinstance(item, tuple) and len(item) == 2:
            s, body = item
            sender = s if isinstance(s, str) else None
            if isinstance(body, dict):
                candidates.append(body)
            elif isinstance(body, str):
                candidates.extend(_try_json_obj(body))
        elif isinstance(item, dict):
            # Native ninja-p2p envelope or wrapper dict.
            from_field = item.get("from")
            if isinstance(from_field, dict):
                fsid = from_field.get("streamId")
                if isinstance(fsid, str):
                    sender = fsid
            elif isinstance(from_field, str):
                sender = from_field
            elif isinstance(item.get("sender"), str):
                sender = item["sender"]
            if "from" not in item and sender is None and isinstance(item.get("streamId"), str) and "type" in item:
                sender = item["streamId"]

            if isinstance(item.get("type"), str):
                msg_type = item["type"]
            payload = item.get("payload")
            if _valid_req_id(item.get("req_id")) is not None:
                # Direct protocol envelope (even if it also carries a dict `message`
                # or uses the `payload` alias for chunk data).
                candidates.append(item)
            elif "payload" in item and ("from" in item or msg_type is not None or "id" in item):
                candidates.extend(_unwrap_payload(payload))
            elif isinstance(item.get("message"), dict):
                candidates.append(item["message"])
            else:
                # Direct protocol message.
                candidates.append(item)

        for cand in candidates:
            kind = cand.get("kind") if isinstance(cand.get("kind"), str) else None
            if kind in KNOWN_KINDS or cand.get("v") == 1 and kind is not None:
                yield sender, cand, msg_type
            elif kind == "capability" or kind == "health.ping" or kind == "health.pong":
                yield sender, cand, msg_type
            elif _valid_req_id(cand.get("req_id")) is not None:
                yield sender, cand, msg_type


def _try_json_obj(text: str) -> list[dict[str, Any]]:
    if len(text) > MAX_TRACKED_BYTES_PER_REQ or not text.lstrip().startswith("{"):
        return []
    try:
        obj = strict_json_loads(text)
    except (ValueError, json.JSONDecodeError, RecursionError):
        return []
    return [obj] if isinstance(obj, dict) else []


def _unwrap_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, str):
        return _try_json_obj(payload)
    if not isinstance(payload, dict):
        return []
    out: list[dict[str, Any]] = []
    if isinstance(payload.get("kind"), str) or _valid_req_id(payload.get("req_id")) is not None:
        out.append(payload)
    result = payload.get("result")
    if isinstance(result, dict):
        out.append(result)
    elif isinstance(result, str):
        out.extend(_try_json_obj(result))
    args = payload.get("args")
    if isinstance(args, dict) and (isinstance(args.get("kind"), str) or _valid_req_id(args.get("req_id")) is not None):
        out.append(args)
    text = payload.get("text")
    if isinstance(text, str):
        out.extend(_try_json_obj(text))
    # If respond() was given a JSON string result, ninja may have kept it as string in result.
    return out


def openai_error_body(message: str, err_type: str = "server_error", code: str | None = None) -> bytes:
    body = {
        "error": {
            "message": _redact_paths(message)[:300],
            "type": err_type,
            "param": None,
            "code": code,
        }
    }
    return strict_json_dumps(body).encode("utf-8")


def _response_error_obj(status: int, body_text: str, fallback_category: str | None) -> dict[str, Any] | None:
    if status < 400 and fallback_category is None:
        return None
    category = fallback_category or _category_for_status(status)
    err_code: Any = category
    err_type: Any = "server_error"
    try:
        parsed = strict_json_loads(body_text) if body_text else None
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            e = parsed["error"]
            if isinstance(e.get("code"), (str, int)) and len(str(e["code"])) <= 64:
                err_code = str(e["code"])
            if isinstance(e.get("type"), str) and len(e["type"]) <= 64:
                err_type = e["type"]
    except (ValueError, json.JSONDecodeError):
        pass
    return {"code": err_code, "type": err_type, "category": category}


def _category_for_status(status: int) -> str:
    if status in (400, 405, 413, 422):
        return ERR_INVALID
    if status in (401, 403):
        return ERR_UNAUTHENTICATED
    if status == 404:
        return ERR_MODEL_MISMATCH
    if status in (408, 504):
        return ERR_DEADLINE
    if status == 429 or status == 503:
        return ERR_CAPACITY
    return ERR_WORKER_FAILED if status >= 500 else ERR_INVALID


# ---------------------------------------------------------------------------
# Local Arcane HTTP execution (no redirects, literal loopback dial only)
# ---------------------------------------------------------------------------


def _http_call_loopback(
    target: LoopbackTarget,
    method: str,
    path: str,
    body: bytes | None,
    headers: Mapping[str, str],
    timeout: float,
    max_bytes: int,
) -> tuple[int, dict[str, str], bytes]:
    """Perform one HTTP request to validated literal loopback. Never follows redirects."""
    full_path = f"{target.base_path}{path}" if target.base_path else path
    conn = target.connection(timeout)
    try:
        conn.putrequest(method, full_path, skip_accept_encoding=False)
        hdrs = {k.lower(): v for k, v in headers.items()}
        if body is not None:
            hdrs.setdefault("content-type", "application/json")
            hdrs["Content-Length"] = str(len(body))
        hdrs.setdefault("Connection", "close")
        for k, v in hdrs.items():
            conn.putheader(k, v)
        conn.endheaders(message_body=body if body else None)
        with conn.getresponse() as resp:
            status = int(resp.status)
            if not 200 <= status < 600 or 300 <= status < 400:
                raise http.client.HTTPException("unexpected upstream status")
            if resp.getheader("Content-Encoding", "identity").lower() != "identity":
                raise http.client.HTTPException("unsupported upstream encoding")
            if resp.length is not None and resp.length > max_bytes:
                raise OverflowError("response body exceeds configured maximum")
            raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise OverflowError("response body exceeds configured maximum")
            if resp.length:
                raise http.client.IncompleteRead(raw)
            return status, filter_safe_headers(resp.getheaders()), raw
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Capability parsing and deterministic peer selection
# ---------------------------------------------------------------------------


def _peer_id_of(p: Mapping[str, Any]) -> str | None:
    for k in ("streamId", "peer_id", "id"):
        v = p.get(k)
        if isinstance(v, str) and v and v != "unknown":
            try:
                v.encode("utf-8")
            except UnicodeEncodeError:
                return None
            return v
    return None


def _collect_peer_layers(p: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], bool]:
    """Return (layers, status_detail_malformed) across outer, statusDetail, capability, capabilities."""
    layers: list[Mapping[str, Any]] = [p]
    sd_malformed = False
    detail = p.get("statusDetail")
    if isinstance(detail, str) and detail.strip():
        try:
            parsed = strict_json_loads(detail)
        except (ValueError, json.JSONDecodeError, RecursionError):
            sd_malformed = True
        else:
            if isinstance(parsed, Mapping):
                layers.append(parsed)
            else:
                sd_malformed = True
    elif detail is not None and not isinstance(detail, str):
        sd_malformed = True
    for key in ("capability", "capabilities"):
        if key in p and p[key] is not None:
            nested = p[key]
            if isinstance(nested, Mapping):
                layers.append(nested)
            else:
                sd_malformed = True
    return layers, sd_malformed


def _parse_capability_detail(p: Mapping[str, Any]) -> dict[str, Any]:
    cap: dict[str, Any] = {}
    detail = p.get("statusDetail")
    if isinstance(detail, str) and detail.lstrip().startswith("{"):
        try:
            parsed = strict_json_loads(detail)
            if isinstance(parsed, dict):
                cap = parsed
        except (ValueError, json.JSONDecodeError, RecursionError):
            cap = {}
    for key in ("capability", "capabilities"):
        nested = p.get(key)
        if isinstance(nested, Mapping):
            merged = dict(cap)
            merged.update(nested)
            cap = merged
    return cap


def _utf8_safe_model_id(mid: Any) -> str | None:
    if not isinstance(mid, str) or not mid:
        return None
    try:
        mid.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return mid


def _advertised_model_ids(p: Mapping[str, Any], cap: Mapping[str, Any]) -> list[str]:
    if "models" in cap:
        raw = cap["models"]
    else:
        raw = p.get("models")
    out: list[str] = []
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, str):
                mid = _utf8_safe_model_id(entry)
                if mid is not None and mid not in out:
                    out.append(mid)
            elif isinstance(entry, Mapping):
                mid = _utf8_safe_model_id(entry.get("model_id") or entry.get("id"))
                if mid is not None and mid not in out:
                    out.append(mid)
    if not out and "models" not in cap and "models" not in p:
        mid = _utf8_safe_model_id(p.get("model"))
        if mid is not None:
            out.append(mid)
    return out


def _peer_lane(p: Mapping[str, Any], cap: Mapping[str, Any]) -> str:
    lane = cap.get("lane")
    if isinstance(lane, str):
        return lane.lower()
    work = p.get("work")
    if isinstance(work, Mapping) and isinstance(work.get("lane"), str):
        return str(work["lane"]).lower()
    lane = p.get("lane")
    if isinstance(lane, str):
        return lane.lower()
    status = p.get("status")
    if isinstance(status, str):
        return status.lower()
    return "idle"


def _peer_is_online(p: Mapping[str, Any], cap: Mapping[str, Any]) -> bool:
    if p.get("online") is False or p.get("reportedConnected") is False:
        return False
    online = p.get("online")
    if online is not True and p.get("connected") is False:
        return False
    status = str(p.get("status", "")).lower()
    if status in ("offline", "unavailable", "stopped", "draining", "error"):
        return False
    if cap.get("healthy") is False:
        return False
    expires = cap.get("expires_unix_ms")
    if isinstance(expires, (int, float)) and not isinstance(expires, bool) and expires > 0:
        if time.time() * 1000.0 > expires:
            return False
    return True


def select_peer(
    peers: Iterable[Mapping[str, Any]] | Mapping[str, Any],
    model: str | None = None,
    allow_peers: Iterable[str] | None = None,
    model_filter: str | None = None,
    ewma_ms: Mapping[str, float] | None = None,
    exclude: Iterable[str] = (),
    rtt_ms: Mapping[str, float] | None = None,
) -> dict[str, Any] | None:
    """Deterministically select an online compatible peer.

    Filters by online state, requested model (when advertised models are given),
    optional model_filter, and allow_peers. Ranks idle before busy, then lowest
    EWMA latency/RTT, then lexical peer_id.
    """
    if isinstance(peers, Mapping):
        peer_list: list[Mapping[str, Any]] = []
        for k, v in peers.items():
            if isinstance(v, Mapping):
                d = dict(v)
                d.setdefault("peer_id", k)
                peer_list.append(d)
    else:
        peer_list = [p for p in peers if isinstance(p, Mapping)]

    allow_set = {a for a in allow_peers} if allow_peers else None
    excl_set = set(exclude)
    ewma = ewma_ms or rtt_ms or {}

    ranked: list[tuple[int, float, str, dict[str, Any]]] = []
    for p in peer_list:
        pid = _peer_id_of(p)
        if pid is None or pid in excl_set:
            continue
        if allow_set is not None and pid not in allow_set:
            continue
        cap = _parse_capability_detail(p)
        if not _peer_is_online(p, cap):
            continue
        lane = _peer_lane(p, cap)
        if lane in ("offline", "draining", "drain", "stopped"):
            continue
        model_ids = _advertised_model_ids(p, cap)
        if model_filter and model_ids and model_filter not in model_ids:
            continue
        if model_filter and not model_ids:
            continue
        if model and model not in model_ids:
            continue
        rtt_val = ewma.get(pid)
        if rtt_val is None:
            raw_rtt = p.get("ewma_ms", p.get("rtt_ms", p.get("latency_ms", 0.0)))
            rtt_val = raw_rtt if isinstance(raw_rtt, (int, float)) else 0.0
        try:
            rtt_f = float(rtt_val)
        except (TypeError, ValueError, OverflowError):
            rtt_f = math.inf
        if not math.isfinite(rtt_f) or rtt_f < 0:
            rtt_f = math.inf
        lane_rank = 0 if lane == "idle" else 1
        out = p if isinstance(p, dict) else dict(p)
        ranked.append((lane_rank, rtt_f, pid, out))

    if not ranked:
        return None
    ranked.sort(key=lambda t: (t[0], t[1], t[2]))
    return ranked[0][3]


# ---------------------------------------------------------------------------
# Phase 2: arcane-cap-v1 capability schema and validation
# ---------------------------------------------------------------------------


def _validate_model_entry_v1(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise ValueError("each capability model entry must be an object")
    mid = entry.get("model_id")
    if not isinstance(mid, str) or not _MODEL_ID_RE.fullmatch(mid) or not mid.strip() or mid.startswith("-"):
        raise ValueError("model_id must be a non-empty safe string")
    quant = entry.get("quant")
    if not isinstance(quant, str) or not (1 <= len(quant) <= 64) or not quant.strip():
        raise ValueError("model quant must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in quant):
        raise ValueError("model quant contains control characters")
    digest = entry.get("weight_digest")
    if not isinstance(digest, str) or not (1 <= len(digest) <= 256) or not digest.strip():
        raise ValueError("model weight_digest must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in digest):
        raise ValueError("model weight_digest contains control characters")
    max_context = entry.get("max_context")
    if type(max_context) is not int or max_context <= 0:
        raise ValueError("model max_context must be a positive exact int")
    kv_dtype = entry.get("kv_dtype")
    if not isinstance(kv_dtype, str) or kv_dtype not in CAP_KV_DTYPES:
        raise ValueError("model kv_dtype is not an allowed dtype")
    out: dict[str, Any] = {
        "model_id": mid,
        "quant": quant,
        "weight_digest": digest,
        "max_context": max_context,
        "kv_dtype": kv_dtype,
    }
    for k, v in entry.items():
        if k not in out:
            out[k] = v
    return out


def _contains_nonfinite(obj: Any, _depth: int = 0) -> bool:
    if _depth > 64:
        return True
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, Mapping):
        return any(_contains_nonfinite(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_nonfinite(v, _depth + 1) for v in obj)
    return False


def validate_capability_v1(
    cap: Mapping[str, Any],
    *,
    now_ms: int | None = None,
    required_trust_tier: int | None = None,
) -> dict[str, Any]:
    """Validate an ``arcane-cap-v1`` capability record; raise ValueError on any invalid field."""
    if not isinstance(cap, Mapping):
        raise ValueError("capability must be a mapping")
    if _contains_nonfinite(cap):
        raise ValueError("capability contains non-finite values")
    try:
        strict_json_dumps(dict(cap)).encode("utf-8")
    except (ValueError, TypeError, RecursionError, UnicodeEncodeError) as exc:
        raise ValueError("capability must be strict JSON serializable") from exc

    now = int(time.time() * 1000) if now_ms is None else now_ms
    if type(now) is not int or now < 0:
        raise ValueError("now_ms must be a non-negative exact int")

    if cap.get("protocol") != CAP_PROTOCOL_V1 or not isinstance(cap.get("protocol"), str):
        raise ValueError("protocol must be arcane-cap-v1")
    peer_id = cap.get("peer_id")
    if _valid_req_id(peer_id) is None:
        raise ValueError("peer_id must be a non-empty safe string")
    epoch = cap.get("epoch")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be a non-negative exact int")

    models = cap.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a non-empty list")
    validated_models: list[dict[str, Any]] = []
    seen_models: set[str] = set()
    for entry in models:
        vm = _validate_model_entry_v1(entry)
        if vm["model_id"] in seen_models:
            raise ValueError("duplicate model_id in capability models")
        seen_models.add(vm["model_id"])
        validated_models.append(vm)

    free_vram = cap.get("free_vram_bytes")
    if type(free_vram) is not int or free_vram < 0:
        raise ValueError("free_vram_bytes must be a non-negative exact int")
    lane = cap.get("lane")
    if not isinstance(lane, str) or lane not in CAP_LANES:
        raise ValueError("lane must be idle, busy, or draining")
    trust_tier = cap.get("trust_tier")
    if type(trust_tier) is not int or trust_tier not in CAP_TRUST_TIERS:
        raise ValueError("trust_tier must be exact int 0, 1, or 2")
    transport_mode = cap.get("transport_mode")
    if not isinstance(transport_mode, str) or transport_mode not in CAP_TRANSPORT_MODES:
        raise ValueError("transport_mode must be direct or relay")
    expires = cap.get("expires_unix_ms")
    if type(expires) is not int or expires <= now:
        raise ValueError("expires_unix_ms must be an exact int greater than now_ms")

    if required_trust_tier is not None:
        if type(required_trust_tier) is not int or required_trust_tier not in CAP_TRUST_TIERS:
            raise ValueError("required_trust_tier must be exact int 0, 1, or 2")
        if trust_tier > required_trust_tier:
            raise ValueError("peer trust_tier exceeds required_trust_tier")

    out: dict[str, Any] = {}
    for k, v in cap.items():
        out[k] = v
    out["protocol"] = CAP_PROTOCOL_V1
    out["peer_id"] = peer_id
    out["models"] = validated_models
    return out


def build_capability_v1(
    peer_id: str,
    models: Iterable[Mapping[str, Any] | str],
    free_vram_bytes: int = 0,
    *,
    lane: str = "idle",
    trust_tier: int = 1,
    transport_mode: str = "direct",
    epoch: int = 0,
    ttl_ms: int = 30000,
    expires_unix_ms: int | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Construct and validate an ``arcane-cap-v1`` capability dict."""
    now = int(time.time() * 1000) if now_ms is None else now_ms
    if type(now) is not int or now < 0:
        raise ValueError("now_ms must be a non-negative exact int")
    if expires_unix_ms is None:
        if type(ttl_ms) is not int or ttl_ms <= 0:
            raise ValueError("ttl_ms must be a positive exact int")
        expires_unix_ms = now + ttl_ms
    if isinstance(models, (str, bytes, bytearray, memoryview, Mapping)):
        raise ValueError("models must be a sequence of model_id strings or mappings, not a bare string or mapping")
    norm_models: list[dict[str, Any]] = []
    for m in models:
        if isinstance(m, str):
            norm_models.append(
                {
                    "model_id": m,
                    "quant": "default",
                    "weight_digest": "unspecified",
                    "max_context": 32768,
                    "kv_dtype": "bf16",
                }
            )
        elif isinstance(m, Mapping):
            norm_models.append(dict(m))
        else:
            raise ValueError("models entries must be mappings or model_id strings")
    cap = {
        "protocol": CAP_PROTOCOL_V1,
        "peer_id": peer_id,
        "epoch": epoch,
        "models": norm_models,
        "free_vram_bytes": free_vram_bytes,
        "lane": lane,
        "trust_tier": trust_tier,
        "transport_mode": transport_mode,
        "expires_unix_ms": expires_unix_ms,
    }
    return validate_capability_v1(cap, now_ms=now)


# ---------------------------------------------------------------------------
# Phase 2: CRC32C binary framing and loopback-only two-lane TCP transport
# ---------------------------------------------------------------------------


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ CRC32C_POLY if (crc & 1) else (crc >> 1)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: bytes) -> int:
    """Compute Castagnoli CRC32C (reflected polynomial 0x82F63B78) as an unsigned int."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("crc32c input must be bytes-like")
    crc = 0xFFFFFFFF
    for b in bytes(data):
        crc = _CRC32C_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


@dataclass(frozen=True)
class BinFrame:
    stream_id: int
    seq: int
    payload: bytes
    lane_kind: int = LANE_BIN
    flags: int = 0
    crc32c: int = 0


def _check_uint(value: Any, bits: int, name: str) -> int:
    if type(value) is not int or not (0 <= value < (1 << bits)):
        raise ValueError(f"{name} must be an exact unsigned {bits}-bit int")
    return value


def pack_bin_frame(
    stream_id: int,
    seq: int,
    payload: bytes,
    *,
    lane_kind: int = LANE_BIN,
    flags: int = 0,
    max_payload_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> bytes:
    """Pack a 32-byte CRC32C-protected binary frame header followed by payload."""
    _check_uint(stream_id, 64, "stream_id")
    _check_uint(seq, 32, "seq")
    _check_uint(lane_kind, 32, "lane_kind")
    _check_uint(flags, 16, "flags")
    if type(max_payload_bytes) is not int or max_payload_bytes < 0:
        raise ValueError("max_payload_bytes must be a non-negative exact int")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError("payload must be bytes-like")
    data = bytes(payload)
    if len(data) > max_payload_bytes or len(data) > 0xFFFFFFFF:
        raise ValueError("payload exceeds max_payload_bytes")
    prefix = BIN_HEADER_STRUCT.pack(
        BIN_MAGIC, BIN_VERSION, flags, stream_id, seq, lane_kind, len(data), 0
    )[:28]
    crc = crc32c(prefix + data)
    header = BIN_HEADER_STRUCT.pack(
        BIN_MAGIC, BIN_VERSION, flags, stream_id, seq, lane_kind, len(data), crc
    )
    return header + data


def unpack_bin_frame(
    header: bytes,
    payload: bytes,
    *,
    max_payload_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> BinFrame:
    """Validate and unpack a 32-byte binary frame; raise BinFrameError on any mismatch."""
    if type(max_payload_bytes) is not int or max_payload_bytes < 0:
        raise ValueError("max_payload_bytes must be a non-negative exact int")
    if not isinstance(header, (bytes, bytearray, memoryview)) or len(header) != BIN_HEADER_STRUCT.size:
        raise BinFrameError("binary header must be exactly 32 bytes")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise BinFrameError("binary payload must be bytes-like")
    hdr_bytes = bytes(header)
    data = bytes(payload)
    try:
        magic, version, flags, stream_id, seq, lane_kind, payload_len, expected_crc = (
            BIN_HEADER_STRUCT.unpack(hdr_bytes)
        )
    except struct.error as exc:
        raise BinFrameError("invalid binary header struct") from exc
    if magic != BIN_MAGIC:
        raise BinFrameError("bad binary frame magic")
    if version != BIN_VERSION:
        raise BinFrameError("unsupported binary frame version")
    if payload_len != len(data):
        raise BinFrameError("binary frame payload length mismatch")
    if payload_len > max_payload_bytes:
        raise BinFrameError("binary frame payload exceeds maximum size")
    if crc32c(hdr_bytes[:28] + data) != expected_crc:
        raise BinFrameError("binary frame CRC32C mismatch")
    return BinFrame(
        stream_id=stream_id,
        seq=seq,
        payload=data,
        lane_kind=lane_kind,
        flags=flags,
        crc32c=expected_crc,
    )


def _tl_recv_exact(sock: socket.socket, n: int, stop: threading.Event) -> bytes | None:
    """Read exactly n bytes; None on clean EOF at boundary, NinjaP2PError on truncation."""
    buf = bytearray()
    while len(buf) < n:
        if stop.is_set():
            return None
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            continue
        except OSError:
            if stop.is_set():
                return None
            raise
        if not chunk:
            if not buf:
                return None
            raise BinFrameError("truncated frame on two-lane stream")
        buf.extend(chunk)
    return bytes(buf)


class _TwoLaneConn:
    def __init__(self, sock: socket.socket, lane: str) -> None:
        self.sock = sock
        self.lane = lane
        self.send_lock = threading.Lock()
        self.expected_seq: dict[int, int] = {}
        self.out_seq: dict[int, int] = {}
        self.closed = False

    def close(self) -> None:
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _two_lane_send_bytes_locked(conn: _TwoLaneConn, raw: bytes) -> None:
    if conn.closed:
        raise NinjaP2PError(f"{conn.lane} lane connection is closed")
    try:
        conn.sock.sendall(raw)
    except OSError:
        conn.close()
        raise


def _two_lane_send_bytes(conn: _TwoLaneConn, raw: bytes) -> None:
    with conn.send_lock:
        _two_lane_send_bytes_locked(conn, raw)


def _tl_queue_put(q: queue.Queue, item: Any, stop: threading.Event) -> bool:
    while not stop.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def _validate_send_bin_args(
    stream_id: Any,
    seq: Any,
    payload: Any,
    flags: Any,
    lane_kind: Any,
    max_payload_bytes: int | None = None,
) -> tuple[int, int | None, bytes, int, int]:
    if payload is None and isinstance(seq, (bytes, bytearray, memoryview)):
        payload = bytes(seq)
        seq = None
    sid = _check_uint(stream_id, 64, "stream_id")
    seq_val = None if seq is None else _check_uint(seq, 32, "seq")
    lk = _check_uint(lane_kind, 32, "lane_kind")
    fl = _check_uint(flags, 16, "flags")
    if payload is None:
        data = b""
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        data = bytes(payload)
    else:
        raise ValueError("payload must be bytes-like or None")
    if max_payload_bytes is not None and (len(data) > max_payload_bytes or len(data) > 0xFFFFFFFF):
        raise ValueError("payload exceeds max_payload_bytes")
    return sid, seq_val, data, fl, lk


def _send_bin_atomic(
    target: _TwoLaneConn,
    stream_id: int,
    seq: int | None,
    payload: bytes,
    flags: int,
    lane_kind: int,
    max_payload_bytes: int,
) -> bytes:
    with target.send_lock:
        if target.closed:
            raise NinjaP2PError("binary lane connection is closed")
        if stream_id not in target.out_seq and len(target.out_seq) >= MAX_TRACKED_STREAMS:
            raise BinFrameError("too many concurrent binary stream IDs")
        prev_next = target.out_seq.get(stream_id, 0)
        if seq is None:
            seq_val = prev_next
        else:
            if seq != prev_next:
                raise BinFrameError("non-contiguous outbound binary sequence (expected next seq)")
            seq_val = seq
        if seq_val > 0xFFFFFFFF:
            raise ValueError("seq must be an exact unsigned 32-bit int")
        packed = pack_bin_frame(
            stream_id,
            seq_val,
            payload,
            lane_kind=lane_kind,
            flags=flags,
            max_payload_bytes=max_payload_bytes,
        )
        _two_lane_send_bytes_locked(target, packed)
        target.out_seq[stream_id] = seq_val + 1
        return packed


def _two_lane_recv_loop(
    conn: _TwoLaneConn,
    stop: threading.Event,
    max_ctrl_bytes: int,
    max_payload_bytes: int,
    ctrl_q: queue.Queue,
    bin_q: queue.Queue,
    on_message: Any,
    enqueue: bool = True,
    wrap_conn: bool = False,
    on_error: Any = None,
) -> None:
    """Reader loop shared by two-lane server connections and client connections."""
    try:
        if conn.lane == "ctrl":
            while not stop.is_set():
                hdr = _tl_recv_exact(conn.sock, 4, stop)
                if hdr is None:
                    break
                (length,) = struct.unpack("<I", hdr)
                if length <= 0 or length > max_ctrl_bytes:
                    raise BinFrameError("control JSON message exceeds size bound or is empty")
                raw = _tl_recv_exact(conn.sock, length, stop)
                if raw is None:
                    raise BinFrameError("truncated control JSON body")
                msg = strict_json_loads(raw)
                if not isinstance(msg, Mapping):
                    raise BinFrameError("control JSON message must be an object")
                if enqueue:
                    q_item = (msg, conn) if wrap_conn else msg
                    if not _tl_queue_put(ctrl_q, q_item, stop):
                        break
                if on_message is not None:
                    on_message(conn, "ctrl", msg)
        else:
            while not stop.is_set():
                hdr32 = _tl_recv_exact(conn.sock, BIN_HEADER_STRUCT.size, stop)
                if hdr32 is None:
                    break
                magic, version, flags, stream_id, seq, lane_kind, payload_len, _crc = (
                    BIN_HEADER_STRUCT.unpack(hdr32)
                )
                if magic != BIN_MAGIC or version != BIN_VERSION:
                    raise BinFrameError("bad binary magic or version on arcane-bin lane")
                if payload_len > max_payload_bytes:
                    raise BinFrameError("binary payload exceeds max_payload_bytes")
                payload = _tl_recv_exact(conn.sock, payload_len, stop)
                if payload is None:
                    raise BinFrameError("truncated binary payload on arcane-bin lane")
                frame = unpack_bin_frame(hdr32, payload, max_payload_bytes=max_payload_bytes)
                prev_next = conn.expected_seq.get(stream_id)
                if prev_next is None:
                    if len(conn.expected_seq) >= MAX_TRACKED_STREAMS:
                        raise BinFrameError("too many concurrent binary stream IDs")
                    if frame.seq != 0:
                        raise BinFrameError("initial binary frame on new stream must have seq=0")
                elif frame.seq != prev_next:
                    raise BinFrameError("non-contiguous binary sequence (gap or duplicate)")
                conn.expected_seq[stream_id] = frame.seq + 1
                if enqueue:
                    q_item = (frame, conn) if wrap_conn else frame
                    if not _tl_queue_put(bin_q, q_item, stop):
                        break
                if on_message is not None:
                    on_message(conn, "bin", frame)
    except (NinjaP2PError, ValueError) as exc:
        err = exc if isinstance(exc, NinjaP2PError) else BinFrameError("invalid control JSON")
        if enqueue:
            target_q = ctrl_q if conn.lane == "ctrl" else bin_q
            _tl_queue_put(target_q, _InboxError(err), stop)
        elif on_error is not None:
            try:
                on_error(err)
            except Exception:
                pass
    except OSError:
        pass
    finally:
        conn.close()


def _tl_new_socket_pair_listener(literal_ip: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in literal_ip else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((literal_ip, port))
        sock.listen(64)
        sock.settimeout(0.2)
    except Exception:
        sock.close()
        raise
    return sock


class TwoLaneTCPServer:
    """Loopback-only two-lane TCP server: ``arcane-ctrl`` JSON + ``arcane-bin`` CRC32C frames."""

    def __init__(
        self,
        host: str | tuple[str, int] = "127.0.0.1",
        port: int = 0,
        *,
        listen: str | None = None,
        handler: Any = None,
        on_ctrl: Any = None,
        on_bin: Any = None,
        max_ctrl_bytes: int = DEFAULT_MAX_BODY_BYTES,
        max_payload_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_conns: int = 64,
    ) -> None:
        if listen is not None:
            host, port = validate_loopback_bind(listen)
        elif isinstance(host, tuple):
            if len(host) != 2 or type(host[1]) is not int:
                raise ValueError("server host tuple must be (host, exact int port)")
            host, port = host[0], host[1]
        elif isinstance(host, str) and ":" in host and host != "::1":
            host, port = validate_loopback_bind(host)
        if type(port) is not int or not (0 <= port <= 65535):
            raise ValueError("server port must be an exact int in 0..65535")
        self.bind_host = _resolve_loopback_literal(str(host).lower(), port)
        if type(max_ctrl_bytes) is not int or type(max_payload_bytes) is not int:
            raise ValueError("lane size bounds must be exact ints")
        if type(max_conns) is not int or max_conns <= 0:
            raise ValueError("max_conns must be a positive exact int")
        self.max_ctrl_bytes = max_ctrl_bytes
        self.max_payload_bytes = max_payload_bytes
        self.max_conns = max_conns
        if self.max_ctrl_bytes <= 0 or self.max_payload_bytes < 0:
            raise ValueError("max_ctrl_bytes must be positive and max_payload_bytes must be non-negative")
        self.handler = handler
        self.on_ctrl = on_ctrl
        self.on_bin = on_bin
        self.last_error: Exception | None = None

        self._ctrl_listener = _tl_new_socket_pair_listener(self.bind_host, port)
        try:
            self._bin_listener = _tl_new_socket_pair_listener(self.bind_host, 0)
        except Exception:
            self._ctrl_listener.close()
            raise
        self.ctrl_address = self._ctrl_listener.getsockname()[:2]
        self.bin_address = self._bin_listener.getsockname()[:2]
        self.address = self.ctrl_address
        self.port = self.ctrl_address[1]
        self.ctrl_port = self.port
        self.listen_port = self.port
        self.bin_port = self.bin_address[1]

        self._stop = threading.Event()
        self._started = False
        self._closed = False
        self._lock = threading.Lock()
        self._ctrl_conns: list[_TwoLaneConn] = []
        self._bin_conns: list[_TwoLaneConn] = []
        self._threads: list[threading.Thread] = []
        self._ctrl_inbox: queue.Queue = queue.Queue(maxsize=512)
        self._bin_inbox: queue.Queue = queue.Queue(maxsize=512)
        self._lane_accept_count: dict[str, int] = {"ctrl": 0, "bin": 0}
        self._lane_turnover: dict[str, bool] = {"ctrl": False, "bin": False}
        self._last_rx_conn: dict[str, _TwoLaneConn | None] = {"ctrl": None, "bin": None}

    def start(self) -> "TwoLaneTCPServer":
        with self._lock:
            if self._closed:
                raise NinjaP2PError("two-lane server is closed")
            if self._started:
                return self
            self._started = True
            for name, listener in (("ctrl", self._ctrl_listener), ("bin", self._bin_listener)):
                t = threading.Thread(
                    target=self._accept_loop, args=(listener, name),
                    name=f"arcane-2lane-srv-accept-{name}", daemon=True,
                )
                self._threads.append(t)
                t.start()
        return self

    def _accept_loop(self, listener: socket.socket, lane: str) -> None:
        while not self._stop.is_set():
            try:
                sock, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                sock.settimeout(0.2)
            except OSError:
                try:
                    sock.close()
                except OSError:
                    pass
                continue
            conn = _TwoLaneConn(sock, lane)
            with self._lock:
                self._ctrl_conns = [c for c in self._ctrl_conns if not c.closed]
                self._bin_conns = [c for c in self._bin_conns if not c.closed]
                self._threads = [t for t in self._threads if t.is_alive()]
                if self._stop.is_set() or self._closed:
                    conn.close()
                    break
                active_conns = len(self._ctrl_conns) + len(self._bin_conns)
                if active_conns >= self.max_conns:
                    conn.close()
                    continue
                (self._ctrl_conns if lane == "ctrl" else self._bin_conns).append(conn)
                self._lane_accept_count[lane] += 1
                if self._lane_accept_count[lane] > 1:
                    self._lane_turnover[lane] = True
                has_cb = ((self.on_ctrl if lane == "ctrl" else self.on_bin) or self.handler) is not None
                t = threading.Thread(
                    target=_two_lane_recv_loop,
                    args=(
                        conn, self._stop, self.max_ctrl_bytes, self.max_payload_bytes,
                        self._ctrl_inbox, self._bin_inbox, self._dispatch_incoming,
                        not has_cb, True, self._record_rx_error,
                    ),
                    name=f"arcane-2lane-srv-rx-{lane}", daemon=True,
                )
                self._threads.append(t)
                t.start()

    def _record_rx_error(self, exc: Exception) -> None:
        self.last_error = exc

    def _dispatch_incoming(self, conn: _TwoLaneConn, lane: str, item: Any) -> None:
        cb = (self.on_ctrl if lane == "ctrl" else self.on_bin) or self.handler
        if cb is None:
            return
        try:
            result = _call_with_supported_args(cb, (item, lane), (item,))
        except Exception as exc:
            self.last_error = exc
            LOGGER.warning("two-lane server handler raised (%s)", type(exc).__name__)
            return
        if result is None:
            return
        try:
            if lane == "ctrl":
                self.send_ctrl(result, conn=conn)
            else:
                if isinstance(result, BinFrame):
                    self.send_bin(
                        result.stream_id, result.seq, result.payload,
                        lane_kind=result.lane_kind, flags=result.flags,
                        conn=conn,
                    )
                else:
                    self.send_bin(item.stream_id, None, result, conn=conn)
        except Exception as exc:
            self.last_error = exc

    def _send_conn(self, lane: str, conn: _TwoLaneConn | None) -> _TwoLaneConn:
        with self._lock:
            all_pool = self._ctrl_conns if lane == "ctrl" else self._bin_conns
            active_pool = [c for c in all_pool if not c.closed]
            if conn is not None:
                if conn.lane != lane:
                    raise NinjaP2PError(f"connection lane mismatch: expected {lane}")
                if conn.closed:
                    raise NinjaP2PError(f"{lane} lane connection is closed")
                if not any(c is conn for c in all_pool):
                    raise NinjaP2PError(f"{lane} lane connection does not belong to this server")
                return conn
            if not active_pool:
                raise NinjaP2PError(f"no connected peer on {lane} lane")
            if len(active_pool) > 1 or self._lane_turnover[lane]:
                raise NinjaP2PError(
                    f"ambiguous {lane} lane send after client turnover or multiple clients; pass conn= from recv_{lane}_from()"
                )
            last_rx = self._last_rx_conn[lane]
            if last_rx is not None and last_rx is not active_pool[0]:
                raise NinjaP2PError(
                    f"originating {lane} lane client disconnected; refusing implicit reply"
                )
            return active_pool[0]

    def send_ctrl(self, obj: Any, *, conn: _TwoLaneConn | None = None) -> None:
        if not isinstance(obj, Mapping):
            raise ValueError("control JSON message must be a JSON object")
        raw = strict_json_dumps(obj).encode("utf-8")
        if len(raw) == 0 or len(raw) > self.max_ctrl_bytes:
            raise ValueError("control JSON message exceeds size bound")
        target = self._send_conn("ctrl", conn)
        _two_lane_send_bytes(target, struct.pack("<I", len(raw)) + raw)

    send_json = send_ctrl

    def send_ctrl_raw(self, raw: bytes, *, conn: _TwoLaneConn | None = None) -> None:
        target = self._send_conn("ctrl", conn)
        _two_lane_send_bytes(target, raw)

    def send_bin(
        self,
        stream_id: int,
        seq: int | bytes | bytearray | memoryview | None = None,
        payload: bytes | None = None,
        *,
        flags: int = 0,
        lane_kind: int = LANE_BIN,
        conn: _TwoLaneConn | None = None,
    ) -> None:
        sid, seq_val, data, fl, lk = _validate_send_bin_args(
            stream_id, seq, payload, flags, lane_kind, max_payload_bytes=self.max_payload_bytes
        )
        target = self._send_conn("bin", conn)
        _send_bin_atomic(target, sid, seq_val, data, fl, lk, self.max_payload_bytes)

    def send_bin_raw(self, raw: bytes, *, conn: _TwoLaneConn | None = None) -> None:
        target = self._send_conn("bin", conn)
        _two_lane_send_bytes(target, raw)

    def recv_ctrl_from(self, timeout: float | None = 5.0) -> tuple[Any, _TwoLaneConn]:
        item = self._ctrl_inbox.get(timeout=timeout)
        if isinstance(item, _InboxError):
            raise item.exc
        return item

    def recv_bin_from(self, timeout: float | None = 5.0) -> tuple[BinFrame, _TwoLaneConn]:
        item = self._bin_inbox.get(timeout=timeout)
        if isinstance(item, _InboxError):
            raise item.exc
        return item

    def recv_ctrl(self, timeout: float | None = 5.0) -> Any:
        msg, conn = self.recv_ctrl_from(timeout=timeout)
        with self._lock:
            self._last_rx_conn["ctrl"] = conn
        return msg

    def recv_bin(self, timeout: float | None = 5.0) -> BinFrame:
        frame, conn = self.recv_bin_from(timeout=timeout)
        with self._lock:
            self._last_rx_conn["bin"] = conn
        return frame

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            conns = list(self._ctrl_conns) + list(self._bin_conns)
            threads = list(self._threads)
        for s in (self._ctrl_listener, self._bin_listener):
            try:
                s.close()
            except OSError:
                pass
        for c in conns:
            c.close()
        for t in threads:
            if t is not threading.current_thread() and t.is_alive():
                t.join(timeout=3.0)
        with self._lock:
            self._ctrl_conns.clear()
            self._bin_conns.clear()

    def __enter__(self) -> "TwoLaneTCPServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()


class TwoLaneTCPClient:
    """Loopback-only two-lane TCP client for ``arcane-ctrl`` and ``arcane-bin`` lanes."""

    def __init__(
        self,
        host: str | tuple[str, int] | TwoLaneTCPServer = "127.0.0.1",
        port: int | tuple[int, int] | None = None,
        *,
        ctrl_port: int | None = None,
        bin_port: int | None = None,
        timeout: float = 5.0,
        max_ctrl_bytes: int = DEFAULT_MAX_BODY_BYTES,
        max_payload_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if ctrl_port is not None and port is None:
            port = ctrl_port
        if isinstance(host, TwoLaneTCPServer):
            bin_port = host.bin_port if bin_port is None else bin_port
            port = host.port if port is None else port
            host = host.bind_host
        elif isinstance(host, tuple):
            if len(host) != 2 or type(host[1]) is not int:
                raise ValueError("client host tuple must be (host, exact int port)")
            host, port = host[0], host[1]
        elif isinstance(port, tuple):
            if len(port) != 2 or type(port[0]) is not int or type(port[1]) is not int:
                raise ValueError("client port tuple must be (exact int ctrl_port, exact int bin_port)")
            port, bin_port = port[0], port[1]
        elif isinstance(host, str) and ":" in host and host != "::1" and port is None:
            h, p = validate_loopback_bind(host)
            host, port = h, p
        if port is None:
            raise ValueError("client port (arcane-ctrl) is required")
        if type(port) is not int or not (1 <= port <= 65535):
            raise ValueError("dial ports must be exact ints in 1..65535")
        self.host = _resolve_loopback_literal(str(host).lower(), port)
        if bin_port is None:
            raise ValueError("explicit bin_port is required when not constructed from a TwoLaneTCPServer")
        if type(bin_port) is not int or not (1 <= bin_port <= 65535):
            raise ValueError("dial ports must be exact ints in 1..65535")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout must be a finite positive number")
        try:
            timeout_f = float(timeout)
        except OverflowError as exc:
            raise ValueError("timeout must be a finite positive number") from exc
        if not math.isfinite(timeout_f) or timeout_f <= 0.0 or timeout_f > 1e7:
            raise ValueError("timeout must be a finite positive number <= 1e7")
        if type(max_ctrl_bytes) is not int or max_ctrl_bytes <= 0:
            raise ValueError("max_ctrl_bytes must be a positive exact int")
        if type(max_payload_bytes) is not int or max_payload_bytes < 0:
            raise ValueError("max_payload_bytes must be a non-negative exact int")
        self.port = port
        self.bin_port = bin_port
        self.timeout = timeout_f
        self.max_ctrl_bytes = max_ctrl_bytes
        self.max_payload_bytes = max_payload_bytes

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._dial_lock = threading.Lock()
        self._closed = False
        self._connected = False
        self._conns: list[_TwoLaneConn] = []
        self._ctrl_conn: _TwoLaneConn | None = None
        self._bin_conn: _TwoLaneConn | None = None
        self._threads: list[threading.Thread] = []
        self._ctrl_inbox: queue.Queue = queue.Queue(maxsize=512)
        self._bin_inbox: queue.Queue = queue.Queue(maxsize=512)
        self.last_error: Exception | None = None

    def connect(self) -> "TwoLaneTCPClient":
        with self._dial_lock:
            with self._lock:
                if self._closed or self._stop.is_set():
                    raise NinjaP2PError("two-lane client is closed")
                if self._connected:
                    return self
                host, port, bin_port, timeout = self.host, self.port, self.bin_port, self.timeout
            literal = _resolve_loopback_literal(host, port)
            s_ctrl = socket.create_connection((literal, port), timeout=timeout)
            try:
                s_bin = socket.create_connection((literal, bin_port), timeout=timeout)
            except Exception:
                s_ctrl.close()
                raise
            try:
                s_ctrl.settimeout(0.2)
                s_bin.settimeout(0.2)
            except OSError:
                s_ctrl.close()
                s_bin.close()
                raise
            with self._lock:
                if self._closed or self._stop.is_set():
                    s_ctrl.close()
                    s_bin.close()
                    raise NinjaP2PError("two-lane client is closed")
                if self._connected:
                    s_ctrl.close()
                    s_bin.close()
                    return self
                c_conn = _TwoLaneConn(s_ctrl, "ctrl")
                b_conn = _TwoLaneConn(s_bin, "bin")
                self._ctrl_conn = c_conn
                self._bin_conn = b_conn
                self._conns = [c_conn, b_conn]
                self._connected = True
                for conn in (c_conn, b_conn):
                    t = threading.Thread(
                        target=_two_lane_recv_loop,
                        args=(
                            conn, self._stop, self.max_ctrl_bytes, self.max_payload_bytes,
                            self._ctrl_inbox, self._bin_inbox, None,
                        ),
                        name=f"arcane-2lane-cli-rx-{conn.lane}", daemon=True,
                    )
                    self._threads.append(t)
                    t.start()
        return self

    def _require_conn(self, lane: str) -> _TwoLaneConn:
        self.connect()
        with self._lock:
            conn = self._ctrl_conn if lane == "ctrl" else self._bin_conn
        if conn is None or conn.closed:
            raise NinjaP2PError(f"{lane} lane connection is closed")
        return conn

    def send_ctrl(self, obj: Any) -> None:
        if not isinstance(obj, Mapping):
            raise ValueError("control JSON message must be a JSON object")
        raw = strict_json_dumps(obj).encode("utf-8")
        if len(raw) == 0 or len(raw) > self.max_ctrl_bytes:
            raise ValueError("control JSON message exceeds size bound")
        conn = self._require_conn("ctrl")
        _two_lane_send_bytes(conn, struct.pack("<I", len(raw)) + raw)

    send_json = send_ctrl

    def send_ctrl_raw(self, raw: bytes) -> None:
        conn = self._require_conn("ctrl")
        _two_lane_send_bytes(conn, raw)

    def send_bin(
        self,
        stream_id: int,
        seq: int | bytes | bytearray | memoryview | None = None,
        payload: bytes | None = None,
        *,
        flags: int = 0,
        lane_kind: int = LANE_BIN,
    ) -> bytes:
        sid, seq_val, data, fl, lk = _validate_send_bin_args(
            stream_id, seq, payload, flags, lane_kind, max_payload_bytes=self.max_payload_bytes
        )
        conn = self._require_conn("bin")
        return _send_bin_atomic(conn, sid, seq_val, data, fl, lk, self.max_payload_bytes)

    def send_bin_raw(self, raw: bytes) -> None:
        conn = self._require_conn("bin")
        _two_lane_send_bytes(conn, raw)

    def recv_ctrl(self, timeout: float | None = None) -> Any:
        t = self.timeout if timeout is None else timeout
        item = self._ctrl_inbox.get(timeout=t)
        if isinstance(item, _InboxError):
            raise item.exc
        return item

    def recv_bin(self, timeout: float | None = None) -> BinFrame:
        t = self.timeout if timeout is None else timeout
        item = self._bin_inbox.get(timeout=t)
        if isinstance(item, _InboxError):
            raise item.exc
        return item

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            conns = list(self._conns)
            threads = list(self._threads)
        for c in conns:
            c.close()
        for t in threads:
            if t is not threading.current_thread() and t.is_alive():
                t.join(timeout=3.0)
        with self._lock:
            self._conns.clear()
            self._ctrl_conn = None
            self._bin_conn = None

    def __enter__(self) -> "TwoLaneTCPClient":
        return self.connect()

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Phase 2: prefix-sticky Highest Random Weight (HRW) peer router
# ---------------------------------------------------------------------------


def _content_blocks_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(p for p in parts if p)
    return ""


def extract_prefix_key(body: bytes | Mapping[str, Any] | None) -> str:
    """Return a non-reversible SHA-256 hex digest of leading system/prefix content.

    Returns ``""`` when no system/prefix content is present or body is not valid
    strict JSON. Raw prompt text is never stored or returned.
    """
    if body is None:
        return ""
    obj: Any = body
    if isinstance(body, (bytes, bytearray, memoryview)):
        try:
            obj = strict_json_loads(bytes(body))
        except (ValueError, UnicodeDecodeError, RecursionError):
            return ""
    elif isinstance(body, Mapping):
        if _contains_nonfinite(body):
            return ""
    else:
        return ""
    if not isinstance(obj, Mapping):
        return ""

    parts: list[str] = []
    messages = obj.get("messages")
    if isinstance(messages, list):
        for m in messages:
            if isinstance(m, Mapping) and m.get("role") in ("system", "developer"):
                text = _content_blocks_text(m.get("content"))
                if text:
                    parts.append(text)
            else:
                break
    if not parts:
        for key in ("system", "instructions", "prefix"):
            text = _content_blocks_text(obj.get(key))
            if text:
                parts.append(text)
                break
    joined = "\n".join(parts)
    if not joined:
        return ""
    try:
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return ""


def hrw_score(prefix_key: str, peer_id: str) -> int:
    """Unsigned 64-bit BLAKE2b rendezvous score for (prefix_key, peer_id)."""
    digest = hashlib.blake2b(
        f"{prefix_key}\x00{peer_id}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big", signed=False)


def _peer_trust_tier(p: Mapping[str, Any], cap: Mapping[str, Any] | None = None) -> int | None:
    """Return the most restrictive exact trust_tier across outer, statusDetail, capability, capabilities."""
    layers, sd_malformed = _collect_peer_layers(p)
    if sd_malformed:
        return None
    if cap is not None:
        layers = [*layers, cap]
    tiers: list[int] = []
    for layer in layers:
        if "trust_tier" in layer:
            raw = layer["trust_tier"]
            if type(raw) is not int or raw not in CAP_TRUST_TIERS:
                return None
            tiers.append(raw)
    if not tiers:
        return 1
    return max(tiers)


def _record_freshness(p: Mapping[str, Any]) -> tuple[int, int]:
    """Return coherent max ``(epoch, expires_unix_ms)`` pair across layers (never mixes layers)."""
    layers, _ = _collect_peer_layers(p)
    best: tuple[int, int] = (-1, -1)
    for layer in layers:
        ev = layer.get("epoch")
        xv = layer.get("expires_unix_ms")
        e_ok = ev if (type(ev) is int and ev >= 0) else -1
        x_ok = xv if (type(xv) is int) else -1
        cand = (e_ok, x_ok)
        if cand > best:
            best = cand
    return best


def _canonical_layer_value(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return (type(val).__name__, val)
    try:
        return ("JSON", json.dumps(val, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, UnicodeEncodeError, RecursionError):
        return ("INVALID", type(val).__name__, repr(val))


def _record_signature(p: Mapping[str, Any]) -> tuple[Any, ...]:
    """Complete validation-relevant equality signature for equal-freshness duplicates."""
    cap = _parse_capability_detail(p)
    layers, sd_malformed = _collect_peer_layers(p)
    protos = tuple(_canonical_layer_value(layer["protocol"]) for layer in layers if "protocol" in layer)
    tier = _peer_trust_tier(p, cap)
    online = _peer_is_online(p, {k: v for k, v in cap.items() if k != "expires_unix_ms"})
    lane = _peer_lane(p, cap)
    lane_entries = tuple(
        (
            _canonical_layer_value(layer["lane"]) if "lane" in layer else None,
            _canonical_layer_value(layer["work"]["lane"])
            if isinstance(layer.get("work"), Mapping) and "lane" in layer["work"]
            else None,
        )
        for layer in layers
    )
    models = tuple(sorted(_advertised_model_ids(p, cap)))
    exp_entries = tuple(
        _canonical_layer_value(layer["expires_unix_ms"])
        for layer in layers
        if "expires_unix_ms" in layer
    )
    v1_entries: list[Any] = []
    for layer in layers:
        if layer.get("protocol") == CAP_PROTOCOL_V1:
            try:
                blob = json.dumps(dict(layer), sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
                v1_entries.append(("V1", blob))
            except (ValueError, TypeError, UnicodeEncodeError, RecursionError):
                v1_entries.append(("INVALID_V1", repr(layer)))
    cap_models_sig = (
        "models" in cap,
        _canonical_layer_value(cap.get("models")) if "models" in cap else None,
        _canonical_layer_value(p.get("model")) if "model" in p else None,
    )
    return (sd_malformed, protos, tier, online, lane, lane_entries, models, exp_entries, tuple(v1_entries), cap_models_sig)


def _canonicalize_peers(raw_peers: Iterable[Any]) -> dict[str, dict[str, Any] | None]:
    """Group and deduplicate peer records by peer_id BEFORE any eligibility filtering.

    Highest ``(epoch, expires_unix_ms)`` wins. Equal-freshness records with conflicting
    security/eligibility attributes map to ``None`` (fail closed).
    """
    if isinstance(raw_peers, Mapping):
        peer_iter: Iterable[Any] = [
            {**v, "peer_id": v.get("peer_id", k)} if isinstance(v, Mapping) else v
            for k, v in raw_peers.items()
        ]
    else:
        peer_iter = raw_peers

    grouped: dict[str, list[tuple[tuple[int, int], Mapping[str, Any]]]] = {}
    for p in peer_iter:
        if not isinstance(p, Mapping):
            continue
        pid = _peer_id_of(p)
        if pid is None:
            continue
        grouped.setdefault(pid, []).append((_record_freshness(p), p))

    canonical: dict[str, dict[str, Any] | None] = {}
    for pid, entries in grouped.items():
        best_fresh = max(f for f, _ in entries)
        winners = [rec for f, rec in entries if f == best_fresh]
        if len(winners) == 1:
            rec = winners[0]
            canonical[pid] = rec if isinstance(rec, dict) else dict(rec)
            continue
        sigs = {_record_signature(rec) for rec in winners}
        if len(sigs) == 1:
            rec = winners[0]
            canonical[pid] = rec if isinstance(rec, dict) else dict(rec)
        else:
            # Conflicting equal-freshness records for the same peer_id: fail closed.
            canonical[pid] = None
    return canonical


def _peer_record_eligible(
    p: Mapping[str, Any],
    pid: str,
    *,
    now_ms: int,
    required_trust_tier: int,
    allow_peers: frozenset[str] | set[str] | None = None,
    exclude_peers: frozenset[str] | set[str] = frozenset(),
) -> tuple[bool, dict[str, Any]]:
    """Shared eligibility predicate used by HRW, legacy routing, Tier-2 gate, and /v1/models."""
    try:
        pid.encode("utf-8")
    except UnicodeEncodeError:
        return False, {}
    if pid in exclude_peers:
        return False, {}
    if allow_peers is not None and pid not in allow_peers:
        return False, {}
    layers, sd_malformed = _collect_peer_layers(p)
    if sd_malformed:
        return False, {}
    cap = _parse_capability_detail(p)
    ineligible_lanes = ("draining", "drain", "offline", "stopped", "unavailable", "error")
    v1_validated: list[dict[str, Any]] = []
    for layer in layers:
        if "expires_unix_ms" in layer:
            exp = layer["expires_unix_ms"]
            if type(exp) is not int or exp <= now_ms:
                return False, {}
        raw_lane = layer.get("lane")
        if isinstance(raw_lane, str) and raw_lane.lower() in ineligible_lanes:
            return False, {}
        work_obj = layer.get("work")
        if isinstance(work_obj, Mapping) and isinstance(work_obj.get("lane"), str):
            if work_obj["lane"].lower() in ineligible_lanes:
                return False, {}
        if layer.get("protocol") == CAP_PROTOCOL_V1:
            try:
                vc = validate_capability_v1(layer, now_ms=now_ms, required_trust_tier=required_trust_tier)
            except ValueError:
                return False, {}
            if vc.get("peer_id") != pid:
                return False, {}
            v1_validated.append(vc)
    if v1_validated:
        first_lane = v1_validated[0]["lane"]
        first_models = v1_validated[0]["models"]
        for vc in v1_validated[1:]:
            if vc["lane"] != first_lane or vc["models"] != first_models:
                return False, {}
        cap = dict(cap)
        cap["lane"] = first_lane
        cap["models"] = first_models
    tier = _peer_trust_tier(p, cap)
    if tier is None or tier > required_trust_tier:
        return False, {}
    if not _peer_is_online(p, {k: v for k, v in cap.items() if k != "expires_unix_ms"}):
        return False, {}
    lane = _peer_lane(p, cap)
    if lane in ineligible_lanes:
        return False, {}
    return True, cap


def select_peer_hrw(
    peers: Iterable[Mapping[str, Any]],
    *,
    model_id: str,
    prefix_key: str = "",
    allow_peers: frozenset[str] | None = None,
    required_trust_tier: int = 1,
    now_ms: int | None = None,
    exclude_peers: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Return eligible peers deterministically ranked by lane idleness then HRW score."""
    if type(required_trust_tier) is not int or required_trust_tier not in CAP_TRUST_TIERS:
        raise ValueError("required_trust_tier must be exact int 0, 1, or 2")
    if not isinstance(model_id, str):
        raise ValueError("model_id must be a string")
    now = int(time.time() * 1000) if now_ms is None else now_ms
    if type(now) is not int:
        raise ValueError("now_ms must be an exact int")

    canonical = _canonicalize_peers(peers)
    ranked: list[tuple[int, int, str, dict[str, Any]]] = []
    for pid, rec in canonical.items():
        if rec is None:
            continue
        ok, cap = _peer_record_eligible(
            rec,
            pid,
            now_ms=now,
            required_trust_tier=required_trust_tier,
            allow_peers=allow_peers,
            exclude_peers=exclude_peers,
        )
        if not ok:
            continue
        model_ids = _advertised_model_ids(rec, cap)
        if model_id and model_id not in model_ids:
            continue
        lane = _peer_lane(rec, cap)
        ranked.append((0 if lane == "idle" else 1, -hrw_score(prefix_key, pid), pid, rec))
    ranked.sort(key=lambda t: (t[0], t[1], t[2]))
    return [t[3] for t in ranked]


# ---------------------------------------------------------------------------
# Phase 2: zero-retry-after-first-token latch
# ---------------------------------------------------------------------------


class FirstTokenLatch:
    """Thread-safe latch: once latched (first token/delta/byte), retries are forbidden."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latched = False

    @property
    def latched(self) -> bool:
        with self._lock:
            return self._latched

    def latch(self) -> bool:
        with self._lock:
            self._latched = True
            return True

    def can_retry(self) -> bool:
        with self._lock:
            return not self._latched

    def execute_with_latch(self, candidates: Iterable[Any], call_fn: Any) -> Any:
        """Run candidates until one succeeds; fail over only on explicit pre-token errors.

        ``call_fn`` is invoked as ``call_fn(candidate, latch)`` (or ``call_fn(candidate)``
        if it accepts one argument) and should call ``latch.latch()`` as soon as the
        first token/delta/byte is emitted or received.
        """
        last_exc: Exception | None = None
        for candidate in candidates:
            with self._lock:
                already_latched = self._latched
            if already_latched:
                raise NinjaP2PError(
                    "cannot attempt candidate after first token was emitted",
                    category=ERR_WORKER_FAILED,
                )
            try:
                result = _call_with_supported_args(call_fn, (candidate, self), (candidate,))
            except Exception as exc:
                if self.latched:
                    raise NinjaP2PError(
                        f"terminal post-first-token failure ({type(exc).__name__}); retry forbidden",
                        category=ERR_WORKER_FAILED,
                    ) from exc
                category = getattr(exc, "category", None)
                if not isinstance(category, str) or not category:
                    category = getattr(exc, "code", None)
                if isinstance(exc, NinjaP2PError) and (not isinstance(category, str) or not category):
                    category = exc.category
                if not isinstance(category, str) or category not in PRETOKEN_RETRYABLE_CATEGORIES:
                    raise
                last_exc = exc
                continue
            else:
                self.latch()
                return result
        if last_exc is not None and isinstance(last_exc, NinjaP2PError):
            raise last_exc
        raise NinjaP2PError("all candidates failed before first token") from last_exc


def execute_with_latch(candidates: Iterable[Any], call_fn: Any, *, latch: FirstTokenLatch | None = None) -> Any:
    """Module-level convenience wrapper around :meth:`FirstTokenLatch.execute_with_latch`."""
    active = latch if latch is not None else FirstTokenLatch()
    return active.execute_with_latch(candidates, call_fn)


# ---------------------------------------------------------------------------
# ProviderBridge
# ---------------------------------------------------------------------------


class ProviderBridge:
    """Serve loopback Arcane over ninja-p2p with fail-closed peer admission."""

    def __init__(
        self,
        arcane_url: str,
        transport: NinjaP2PTransport | None = None,
        *,
        peer_id: str = "arcane-provider",
        allow_peers: Iterable[str] | None = None,
        allow_any_room_peer: bool = False,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_inflight: int = DEFAULT_MAX_INFLIGHT,
        idle_refresh_s: float = 15.0,
        poll_interval_s: float = 0.01,
        idle_poll_interval_s: float = 0.05,
        state_dir: str | None = None,
        api_token_env: str | None = None,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        ninja_p2p_bin: str = "ninja-p2p",
        transport_env: Mapping[str, str] | None = None,
        trust_tier: int = 1,
        gpu: str = "arcane-xpu",
        lane: str = "arcane",
        local_timeout_s: float = 300.0,
        zero_archive: bool = True,
    ) -> None:
        self.target = validate_loopback_arcane_url(arcane_url)
        self.peer_id = peer_id
        self.allow_peers = set(allow_peers or ())
        self.allow_any_room_peer = bool(allow_any_room_peer)
        self.max_body_bytes = int(max_body_bytes)
        self.max_response_bytes = int(max_response_bytes)
        self.max_inflight = max(1, int(max_inflight))
        self.idle_refresh_s = max(0.5, float(idle_refresh_s))
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.idle_poll_interval_s = max(0.01, float(idle_poll_interval_s))
        self.zero_archive = bool(zero_archive)
        self.api_token_env = api_token_env
        self.max_frame_bytes = min(max(1024, int(max_frame_bytes)), DEFAULT_MAX_FRAME_BYTES)
        self.trust_tier = int(trust_tier)
        self.gpu_label = gpu
        self.lane_label = lane
        self.local_timeout_s = float(local_timeout_s)
        self.transport = transport or SubprocessNinjaP2PTransport(
            peer_id,
            ninja_p2p_bin=ninja_p2p_bin,
            state_dir=state_dir,
            env=transport_env,
            zero_archive=self.zero_archive,
        )
        if api_token_env and isinstance(self.transport, SubprocessNinjaP2PTransport):
            self.transport._env.pop(api_token_env, None)
        self._stop = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._closed = False
        self._inflight = 0
        self._inflight_lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(self.max_inflight)
        self._pool = ThreadPoolExecutor(max_workers=self.max_inflight, thread_name_prefix="arcane-prov")
        self._chunks = ChunkReassembler(ttl_s=30.0, max_groups=64)
        self._seen_reqs = TTLCache(max_items=4096, ttl_s=600.0)
        self._models: list[dict[str, Any]] = []
        self._healthy = False
        self._last_advertise = 0.0
        self._last_rx = 0.0

    def _peer_allowed(self, peer_id: str | None) -> bool:
        if not _valid_req_id(peer_id):
            return False
        if self.allow_any_room_peer:
            return True
        if self.allow_peers and peer_id in self.allow_peers:
            return True
        return False

    def _local_headers(self, stream: bool = False) -> dict[str, str]:
        headers = {"Accept": "text/event-stream" if stream else "application/json"}
        if self.api_token_env:
            token = os.environ.get(self.api_token_env)
            if token:
                if not token.isascii() or not token.isprintable():
                    raise ValueError("invalid local bearer token")
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def poll_local_arcane(self) -> None:
        healthy = False
        models: list[dict[str, Any]] = []
        try:
            status, _, raw = _http_call_loopback(
                self.target, "GET", "/health", None, self._local_headers(), 5.0, 1024 * 1024
            )
            healthy = 200 <= status < 300
        except (OSError, ValueError, OverflowError, http.client.HTTPException):
            healthy = False
        try:
            mstatus, _, mraw = _http_call_loopback(
                self.target, "GET", "/v1/models", None, self._local_headers(), 5.0, 2 * 1024 * 1024
            )
            if 200 <= mstatus < 300:
                parsed = strict_json_loads(mraw)
                data = parsed.get("data") if isinstance(parsed, dict) else None
                if isinstance(data, list):
                    for item in data[:32]:
                        if isinstance(item, dict):
                            mid = item.get("id") or item.get("model_id")
                            if isinstance(mid, str) and mid and _MODEL_ID_RE.match(mid):
                                entry: dict[str, Any] = {"model_id": mid, "id": mid, "kv_dtype": "bf16"}
                                rev = item.get("revision")
                                if isinstance(rev, str) and len(rev) <= 128:
                                    entry["revision"] = rev
                                models.append(entry)
        except (OSError, OverflowError, ValueError, RecursionError, http.client.HTTPException):
            pass
        self._healthy = healthy
        self._models = models

    def build_capability(self) -> dict[str, Any]:
        lane_state = "idle" if (self._healthy and self._inflight_count() == 0) else "busy"
        now_ms = int(time.time() * 1000)
        ttl_ms = int(max(self.idle_refresh_s * 3.0, 30.0) * 1000)
        return {
            "v": 1,
            "kind": "capability",
            "peer_id": self.peer_id,
            "lane": lane_state,
            "healthy": self._healthy,
            "models": self._models,
            "inflight": self._inflight_count(),
            "max_inflight": self.max_inflight,
            "max_prompt_bytes": self.max_body_bytes,
            "max_output_tokens": 4096,
            "kv_dtype": "bf16",
            "trust_tier": self.trust_tier,
            "capabilities": ["arcane_infer_v1", "sse", "chunked_frames"],
            "expires_unix_ms": now_ms + ttl_ms,
        }

    def advertise(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_advertise) < self.idle_refresh_s:
            return
        self.poll_local_arcane()
        cap = self.build_capability()
        detail = strict_json_dumps(cap)
        if len(detail.encode("utf-8")) > 6000:
            cap["models"] = cap["models"][:8]
            detail = strict_json_dumps(cap)
        lane_state = "idle" if (self._healthy and self._inflight_count() == 0) else "busy"
        try:
            try:
                self.transport.set_status(lane_state, detail, lane=lane_state, gpu=self.gpu_label)
            except TypeError:
                self.transport.set_status(lane_state, detail)
        except Exception as exc:
            LOGGER.warning("provider status advertisement failed (%s)", type(exc).__name__)
        self._last_advertise = now

    def _inflight_count(self) -> int:
        with self._inflight_lock:
            return self._inflight

    def _send_frames(self, target_peer: str, frames: Iterable[dict[str, Any]]) -> None:
        for frame in frames:
            self.transport.respond(target_peer, str(frame.get("req_id") or ""), frame)

    def _send_error_resp(
        self, peer_id: str, req_id: str, status: int, message: str, category: str, path: str = ""
    ) -> None:
        body = openai_error_body(message, "invalid_request_error" if status < 500 else "server_error", category).decode()
        resp = {
            "v": 1,
            "kind": KIND_RESP,
            "req_id": req_id,
            "status": status,
            "headers": {"content-type": "application/json"},
            "body": body,
            "error": {"code": category, "category": category},
        }
        try:
            self._send_frames(peer_id, encode_envelope_frames(resp, self.max_frame_bytes))
        except Exception as exc:
            LOGGER.warning("failed to deliver error envelope (%s)", type(exc).__name__)
        LOGGER.info("path=%s status=%d bytes=%d err=%s", path or "-", status, len(body), category)

    def handle_envelope(self, sender: str | None, env: Mapping[str, Any], *, _background: bool = False) -> None:
        if not _valid_req_id(sender) or not _valid_frame(env, MAX_TRACKED_BYTES_PER_REQ):
            return
        if env.get("kind") != KIND_REQ:
            if env.get("kind") == "health.ping" and self._peer_allowed(sender):
                try:
                    self.transport.dm(sender, {"v": 1, "kind": "health.pong", "ts": time.time()})
                except Exception:
                    pass
            return

        req_id = _valid_req_id(env.get("req_id"))
        if req_id is None:
            return
        path_raw = env.get("path") if isinstance(env.get("path"), str) else ""
        safe_path_for_log = path_raw if path_raw in ALLOWED_FORWARD_PATHS else "-"

        if not self._peer_allowed(sender):
            self._send_error_resp(sender, req_id, 403, "peer is not allowlisted", ERR_UNAUTHENTICATED, safe_path_for_log)
            return
        if not self._seen_reqs.claim((sender, req_id)):
            return

        try:
            path = validate_forward_path(env.get("path"))
            method = validate_method_for_path(env.get("method"), path)
        except ValueError:
            self._send_error_resp(sender, req_id, 400, "method or path not allowed", ERR_INVALID, safe_path_for_log)
            return

        body = env.get("body", "")
        if not isinstance(body, str):
            self._send_error_resp(sender, req_id, 400, "body must be a UTF-8 string", ERR_INVALID, path)
            return
        body_bytes = body.encode("utf-8")
        max_body = self.max_body_bytes
        cap_hint = env.get("max_body_bytes")
        if isinstance(cap_hint, int) and not isinstance(cap_hint, bool) and 0 < cap_hint < max_body:
            max_body = cap_hint
        if len(body_bytes) > max_body:
            self._send_error_resp(sender, req_id, 413, "request body exceeds limit", ERR_INVALID, path)
            return

        try:
            if not isinstance(env.get("stream", False), bool) or not isinstance(env.get("headers", {}), Mapping):
                raise ValueError
            if method == "POST":
                if not isinstance(strict_json_loads(body), dict):
                    raise ValueError
            elif body:
                raise ValueError
        except ValueError:
            self._send_error_resp(sender, req_id, 400, "invalid request envelope or JSON body", ERR_INVALID, path)
            return

        if self._stop.is_set() or not self._slots.acquire(blocking=False):
            # Capacity refusal before execution starts: peer error / not_started class.
            self._send_error_resp(sender, req_id, 503, "provider at capacity", ERR_CAPACITY, path)
            return

        with self._inflight_lock:
            self._inflight += 1
        def execute() -> None:
            try:
                self._serve_request(sender, req_id, method, path, body_bytes, env)
            finally:
                with self._inflight_lock:
                    self._inflight -= 1
                self._slots.release()

        if _background:
            try:
                self._pool.submit(execute)
            except RuntimeError:
                with self._inflight_lock:
                    self._inflight -= 1
                self._slots.release()
        else:
            execute()

    def _serve_request(
        self, sender: str, req_id: str, method: str, path: str, body_bytes: bytes, env: Mapping[str, Any]
    ) -> None:
        t0 = time.monotonic()
        try:
            status, hdrs, raw_resp, err_cat = self._execute_local(method, path, body_bytes, env)
        except Exception:
            status, hdrs, raw_resp, err_cat = (
                502,
                {"content-type": "application/json"},
                openai_error_body("local upstream failure", "server_error", ERR_WORKER_FAILED),
                ERR_WORKER_FAILED,
            )

        latency_ms = int((time.monotonic() - t0) * 1000)
        try:
            body_text = raw_resp.decode("utf-8")
            body_b64: str | None = None
        except UnicodeDecodeError:
            body_text = ""
            body_b64 = base64.b64encode(raw_resp).decode("ascii")
        resp_env: dict[str, Any] = {
            "v": 1,
            "kind": KIND_RESP,
            "req_id": req_id,
            "status": status,
            "headers": hdrs,
            "body": body_text,
            "error": _response_error_obj(status, body_text, err_cat if status >= 400 else None),
        }
        if body_b64 is not None:
            resp_env["body_b64"] = body_b64
        try:
            frames = encode_envelope_frames(resp_env, self.max_frame_bytes)
        except (ValueError, RecursionError):
            self._send_error_resp(sender, req_id, 502, "response cannot be framed", ERR_WORKER_FAILED, path)
            return
        try:
            self._send_frames(sender, frames)
        except Exception as exc:
            LOGGER.warning("failed to send response (%s)", type(exc).__name__)
            err_cat = err_cat or ERR_TRANSPORT

        err_field = err_cat or "-"
        LOGGER.info(
            "path=%s status=%d bytes=%d latency_ms=%d err=%s",
            path, status, len(raw_resp), latency_ms, err_field,
        )

    def _execute_local(
        self, method: str, path: str, body_bytes: bytes, env: Mapping[str, Any]
    ) -> tuple[int, dict[str, str], bytes, str | None]:
        fwd_headers = filter_safe_headers(env.get("headers") if isinstance(env.get("headers"), Mapping) else None)
        fwd_headers.update(self._local_headers(env.get("stream", False)))

        payload = body_bytes if method == "POST" else None
        max_resp = self.max_response_bytes
        peer_cap = env.get("max_response_bytes")
        if isinstance(peer_cap, int) and not isinstance(peer_cap, bool) and 0 < peer_cap < max_resp:
            max_resp = peer_cap
        try:
            status, hdrs, raw = _http_call_loopback(
                self.target, method, path, payload, fwd_headers, self.local_timeout_s, max_resp
            )
        except OverflowError:
            return 502, {"content-type": "application/json"}, openai_error_body("upstream response too large", "server_error", ERR_WORKER_FAILED), ERR_WORKER_FAILED
        except (socket.timeout, TimeoutError):
            return 504, {"content-type": "application/json"}, openai_error_body("upstream timed out", "timeout_error", ERR_DEADLINE), ERR_DEADLINE
        except ConnectionRefusedError:
            return 502, {"content-type": "application/json"}, openai_error_body("local upstream unreachable", "server_error", ERR_NOT_STARTED), ERR_NOT_STARTED
        except (OSError, http.client.HTTPException):
            return 502, {"content-type": "application/json"}, openai_error_body("invalid upstream response", "server_error", ERR_WORKER_FAILED), ERR_WORKER_FAILED
        if "content-type" not in hdrs:
            hdrs["content-type"] = "application/json"
        return status, hdrs, raw, (None if status < 400 else _category_for_status(status))

    def serve_forever(self, stop_event: threading.Event | None = None) -> None:
        external_stop = stop_event

        def _handle_signal(signum: int, frame: Any) -> None:
            self._stop.set()

        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    signal.signal(sig, _handle_signal)
                except (ValueError, OSError):
                    pass

        LOGGER.warning("%s", PRIVACY_WARNING)
        LOGGER.warning("%s", RELAY_WARNING)
        self.transport.start()
        try:
            self.advertise(force=True)
            while not self._stop.is_set() and not (external_stop and external_stop.is_set()):
                self._loop_once()
        finally:
            self.stop()

    def run(self, stop_event: threading.Event | None = None) -> None:
        self.serve_forever(stop_event=stop_event)

    def _inbox_pending(self) -> bool | None:
        try:
            return getattr(self.transport, "has_pending_inbox", lambda: None)()
        except Exception:
            return None

    def _loop_once(self) -> None:
        pending = self._inbox_pending()
        raw: list[Any] = []
        if pending is not False:
            try:
                raw = _transport_read(self.transport, 16)
            except Exception as exc:
                LOGGER.warning("provider read failed (%s)", type(exc).__name__)
                raw = []

        if raw:
            self._last_rx = time.monotonic()
        # Reassemble chunk frames before dispatching complete request envelopes.
        for sender, msg, _ in iter_envelope_items(raw):
            if not _valid_frame(msg, self.max_frame_bytes):
                continue
            if msg.get("kind") == KIND_CHUNK:
                if not self._peer_allowed(sender):
                    continue
                msg = self._chunks.add(sender, msg)
                if msg is None:
                    continue
            self.handle_envelope(sender, msg, _background=True)

        now = time.monotonic()
        if (now - self._last_advertise) >= self.idle_refresh_s:
            self.advertise(force=True)
        self._chunks.cleanup()
        if pending is True and raw:
            # Inbox reported work and yielded a batch: drain again immediately.
            return
        if pending is False:
            active = self._inflight_count() > 0 or (now - self._last_rx) < 2.0
            self._stop.wait(self.poll_interval_s if active else self.idle_poll_interval_s)
        elif len(raw) < 16:
            self._stop.wait(self.poll_interval_s)

    def stop(self) -> None:
        self._stop.set()
        with self._shutdown_lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=True)
        try:
            self.transport.stop()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Client proxy mode
# ---------------------------------------------------------------------------


@dataclass
class PendingRequest:
    req_id: str
    peer_id: str
    created: float
    done: threading.Event = field(default_factory=threading.Event)
    response: dict[str, Any] | None = None
    body: bytearray = field(default_factory=bytearray)
    headers: dict[str, str] = field(default_factory=dict)
    chunks: ChunkReassembler = field(default_factory=lambda: ChunkReassembler(max_groups=8))
    latch: FirstTokenLatch | None = None
    saw_chunk: bool = False
    saw_chunk_veto: bool = False
    retry_vetoed: bool = False
    first_error_status: int | None = None
    envelope_error_present: bool = False
    envelope_error_category: str | None = None


class ProxyBridge:
    """Loopback OpenAI-compatible HTTP proxy routing requests over ninja-p2p."""

    def __init__(
        self,
        listen: str = "127.0.0.1:8081",
        peer: str = "auto",
        transport: NinjaP2PTransport | None = None,
        *,
        peer_id: str = "arcane-client",
        timeout_s: float = 120.0,
        model_filter: str | None = None,
        max_inflight: int = DEFAULT_MAX_INFLIGHT,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        state_dir: str | None = None,
        allow_peers: Iterable[str] | None = None,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        poll_interval_s: float = 0.01,
        idle_poll_interval_s: float = 0.05,
        idle_refresh_s: float = 5.0,
        ninja_p2p_bin: str = "ninja-p2p",
        transport_env: Mapping[str, str] | None = None,
        zero_archive: bool = True,
        accept_tier2_privacy_warning: bool = False,
    ) -> None:
        self.bind_host, self.bind_port = validate_loopback_bind(listen)
        self.peer = peer or "auto"
        if type(accept_tier2_privacy_warning) is not bool:
            raise ValueError("accept_tier2_privacy_warning must be an exact bool")
        self.accept_tier2_privacy_warning = accept_tier2_privacy_warning
        self.peer_id = peer_id
        self.timeout_s = max(0.5, float(timeout_s))
        self.model_filter = model_filter
        self.max_inflight = max(1, int(max_inflight))
        self._shutdown_lock = threading.Lock()
        self._closed = False
        self.max_body_bytes = int(max_body_bytes)
        self.max_response_bytes = int(max_response_bytes)
        self.max_frame_bytes = min(max(1024, int(max_frame_bytes)), DEFAULT_MAX_FRAME_BYTES)
        self.allow_peers = set(allow_peers or ())
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.idle_poll_interval_s = max(0.01, float(idle_poll_interval_s))
        self.zero_archive = bool(zero_archive)
        self.idle_refresh_s = max(0.5, float(idle_refresh_s))
        self.transport = transport or SubprocessNinjaP2PTransport(
            peer_id,
            ninja_p2p_bin=ninja_p2p_bin,
            state_dir=state_dir,
            env=transport_env,
            zero_archive=self.zero_archive,
        )

        self._stop = threading.Event()
        self._peers_lock = threading.Lock()
        self._peers_cache: list[dict[str, Any]] = []
        self._last_peer_refresh = 0.0
        self._ewma: dict[str, float] = {}
        self._ewma_last_seen: dict[str, float] = {}
        self._pending_lock = threading.Lock()
        self._pending: dict[str, PendingRequest] = {}
        self._httpd: ProxyHTTPServer | None = None
        self._threads: list[threading.Thread] = []

    # ---- lifecycle ---------------------------------------------------------

    def serve_forever(self, stop_event: threading.Event | None = None) -> None:
        if threading.current_thread() is threading.main_thread():
            def _handle_signal(signum: int, frame: Any) -> None:
                self._stop.set()

            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, _handle_signal)

        # A bounded accept wait avoids shutdown() racing startup or waiting
        # on the serving thread itself. The serving thread owns the socket.
        with ProxyHTTPServer((self.bind_host, self.bind_port), self) as httpd:
            self._httpd = httpd
            httpd.timeout = 0.1
            self.bind_host, self.bind_port = httpd.server_address[:2]
            try:
                self.start_background()
                while not self._stop.is_set() and not (stop_event and stop_event.is_set()):
                    httpd.handle_request()
            finally:
                self.stop()

    def run(self, stop_event: threading.Event | None = None) -> None:
        self.serve_forever(stop_event=stop_event)

    def start_background(self) -> None:
        """Start transport and polling threads without binding HTTP (for tests/embedding)."""
        LOGGER.warning("%s", PRIVACY_WARNING)
        LOGGER.warning("%s", RELAY_WARNING)
        self.transport.start()
        if not self._threads:
            self._threads = [
                threading.Thread(target=self._poll_loop, name="arcane-proxy-poll", daemon=True),
                threading.Thread(target=self._cleanup_loop, name="arcane-proxy-clean", daemon=True),
            ]
            for t in self._threads:
                t.start()

    def stop(self) -> None:
        self._stop.set()
        with self._shutdown_lock:
            if self._closed:
                return
            self._closed = True
        with self._pending_lock:
            for pr in self._pending.values():
                if not pr.done.is_set():
                    pr.response = self._make_error_envelope(pr.req_id, 503, "proxy shutting down", ERR_CANCELLED)
                    pr.done.set()
        for thread in self._threads:
            if thread is not threading.current_thread() and thread.is_alive():
                thread.join()
        try:
            self.transport.stop()
        except Exception:
            pass

    # ---- peers and routing --------------------------------------------------

    def refresh_peers(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        if not force and (now - self._last_peer_refresh) < min(self.idle_refresh_s, 2.0):
            with self._peers_lock:
                return list(self._peers_cache)
        cleaned: list[dict[str, Any]] = []
        try:
            raw_obj = self.transport.peers()
            if isinstance(raw_obj, Mapping):
                raw: list[Any] = [
                    {**v, "peer_id": v.get("peer_id", k)} if isinstance(v, Mapping) else v
                    for k, v in raw_obj.items()
                ]
            else:
                raw = list(raw_obj)
            for p in raw:
                if not isinstance(p, Mapping):
                    continue
                pid = _peer_id_of(p)
                if pid is None or pid == self.peer_id:
                    continue
                if self.allow_peers and pid not in self.allow_peers:
                    continue
                if self.peer != "auto" and pid != self.peer:
                    continue
                cleaned.append(p if isinstance(p, dict) else dict(p))
        except Exception as exc:
            LOGGER.warning("proxy peers refresh failed (%s)", type(exc).__name__)
            cleaned = []
        with self._peers_lock:
            self._peers_cache = cleaned
        self._last_peer_refresh = now
        return cleaned

    def online_peer_summary(self) -> list[dict[str, Any]]:
        peers = self.refresh_peers()
        out: list[dict[str, Any]] = []
        for p in peers:
            pid = _peer_id_of(p)
            if not pid:
                continue
            cap = _parse_capability_detail(p)
            online = _peer_is_online(p, cap) and bool(p.get("online", True))
            out.append(
                {
                    "peer_id": pid,
                    "online": online,
                    "status": str(p.get("status", "unknown")),
                    "lane": _peer_lane(p, cap),
                    "models": _advertised_model_ids(p, cap),
                    "ewma_ms": round(self._ewma.get(pid, 0.0), 2) if pid in self._ewma else None,
                }
            )
        return sorted(out, key=lambda d: d["peer_id"])

    def peer_introspection(self) -> tuple[int, dict[str, str], bytes]:
        """Local-only peer introspection; never forwards and never emits secrets."""
        try:
            raw_peers = self.transport.peers()
        except Exception:
            with self._peers_lock:
                raw_peers = list(self._peers_cache)
        with self._peers_lock:
            ewma = dict(self._ewma)
            last_seen = dict(self._ewma_last_seen)
        now_mono = time.monotonic()
        rows: list[dict[str, Any]] = []
        for p in raw_peers:
            if not isinstance(p, Mapping):
                continue
            pid = _peer_id_of(p)
            if pid is None or pid == self.peer_id:
                continue
            cap = _parse_capability_detail(p)
            online = bool(_peer_is_online(p, cap))
            lane = _peer_lane(p, cap)
            status = p.get("status")
            if not isinstance(status, str) or not status:
                status = lane if online else "offline"
            gpu = cap.get("gpu", p.get("gpu"))
            if not isinstance(gpu, str):
                work = p.get("work")
                gpu = work.get("gpu", "") if isinstance(work, Mapping) and isinstance(work.get("gpu"), str) else ""
            models = _advertised_model_ids(p, cap)
            if self.model_filter:
                models = [m for m in models if m == self.model_filter]
            rtt_val = ewma.get(pid)
            try:
                rtt_ms = float(rtt_val) if rtt_val is not None else None
            except (TypeError, ValueError, OverflowError):
                rtt_ms = None
            if rtt_ms is not None and not math.isfinite(rtt_ms):
                rtt_ms = None
            seen_ts = last_seen.get(pid)
            age_s: float | None = None
            if isinstance(seen_ts, (int, float)) and not isinstance(seen_ts, bool):
                age = now_mono - float(seen_ts)
                if math.isfinite(age):
                    age_s = max(0.0, age)
            rows.append(
                {
                    "id": _redact_paths(pid),
                    "online": online,
                    "status": _redact_paths(status),
                    "models": [_redact_paths(m) for m in models],
                    "ewma_rtt_ms": rtt_ms,
                    "gpu": _redact_paths(gpu),
                    "lane": _redact_paths(lane),
                    "allowlisted": bool(not self.allow_peers or pid in self.allow_peers),
                    "last_seen_age_s": age_s,
                }
            )
        rows.sort(key=lambda r: r["id"])
        body = strict_json_dumps(
            {
                "object": "list",
                "mode": self.peer,
                "peer_count": len(rows),
                "data": rows,
                "privacy_warning": PRIVACY_WARNING,
                "relay_warning": RELAY_WARNING,
            }
        ).encode("utf-8")
        return 200, {"Content-Type": "application/json"}, body

    @property
    def effective_max_trust_tier(self) -> int:
        return 2 if self.accept_tier2_privacy_warning else 1

    def _peer_tier_allowed(self, p: Mapping[str, Any]) -> bool:
        cap = _parse_capability_detail(p)
        tier = _peer_trust_tier(p, cap)
        return tier is not None and tier <= self.effective_max_trust_tier

    def _lookup_peer_record(self, pid: str, *, force_fresh: bool = False) -> tuple[Mapping[str, Any] | None, bool]:
        """Return (canonical_record_or_None, lookup_ok). When force_fresh=True, bypasses 2 s cache."""
        try:
            raw = self.transport.peers() if force_fresh else self.refresh_peers()
            canonical = _canonicalize_peers(raw)
        except Exception:
            return None, False
        if pid not in canonical:
            return None, True
        rec = canonical[pid]
        if rec is None:
            # Conflicting equal-freshness records for this peer_id -> fail closed.
            return None, False
        return rec, True

    def _tier2_gate_error(self, pid: str) -> tuple[int, dict[str, str], bytes] | None:
        rec, ok = self._lookup_peer_record(pid, force_fresh=True)
        if not ok or rec is None:
            return self._http_error(
                403,
                "peer record is missing, conflicting, or directory lookup failed",
                "invalid_request_error",
                ERR_UNAUTHENTICATED,
            )
        now_ms = int(time.time() * 1000)
        elig_ok, _cap = _peer_record_eligible(
            rec,
            pid,
            now_ms=now_ms,
            required_trust_tier=self.effective_max_trust_tier,
        )
        if not elig_ok:
            return self._http_error(
                403,
                "peer record failed eligibility or trust-tier policy",
                "invalid_request_error",
                ERR_UNAUTHENTICATED,
            )
        return None

    def _ranked_candidates(self, model: str | None, exclude: set[str], *, prefix_key: str = "") -> list[str]:
        now_ms = int(time.time() * 1000)
        raw = self.refresh_peers(force=(time.monotonic() - self._last_peer_refresh > 2.0))
        canonical = _canonicalize_peers(raw)
        peers: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        cap_by_pid: dict[str, dict[str, Any]] = {}
        for pid, rec in canonical.items():
            if rec is None:
                continue
            ok, cap = _peer_record_eligible(
                rec,
                pid,
                now_ms=now_ms,
                required_trust_tier=self.effective_max_trust_tier,
                allow_peers=self.allow_peers if self.allow_peers else None,
                exclude_peers=exclude,
            )
            if ok:
                peers.append((pid, rec, cap))
                cap_by_pid[pid] = cap
        if prefix_key:
            effective_model = model or self.model_filter or ""
            hrw_ranked = select_peer_hrw(
                [rec for _pid, rec, _cap in peers],
                model_id=effective_model,
                prefix_key=prefix_key,
                allow_peers=frozenset(self.allow_peers) if self.allow_peers else None,
                required_trust_tier=self.effective_max_trust_tier,
                now_ms=now_ms,
                exclude_peers=frozenset(exclude),
            )
            selected: list[str] = []
            for pick in hrw_ranked:
                pid = _peer_id_of(pick)
                if pid is None or pid not in cap_by_pid:
                    continue
                if self.model_filter and self.model_filter not in _advertised_model_ids(pick, cap_by_pid[pid]):
                    continue
                if pid not in selected:
                    selected.append(pid)
                if len(selected) >= 4:
                    break
            return selected
        # Non-prefix path: rank directly using validated cap_by_pid (never re-merge unvalidated siblings).
        with self._peers_lock:
            ewma = self._ewma.copy()
        ranked: list[tuple[int, float, str]] = []
        for pid, rec, cap in peers:
            lane = _peer_lane(rec, cap)
            if lane in ("offline", "draining", "drain", "stopped", "unavailable", "error"):
                continue
            model_ids = _advertised_model_ids(rec, cap)
            if self.model_filter and (not model_ids or self.model_filter not in model_ids):
                continue
            if model and model not in model_ids:
                continue
            rtt_val = ewma.get(pid)
            if rtt_val is None:
                raw_rtt = rec.get("ewma_ms", rec.get("rtt_ms", rec.get("latency_ms", 0.0)))
                rtt_val = raw_rtt if isinstance(raw_rtt, (int, float)) else 0.0
            try:
                rtt_f = float(rtt_val)
            except (TypeError, ValueError, OverflowError):
                rtt_f = math.inf
            if not math.isfinite(rtt_f) or rtt_f < 0:
                rtt_f = math.inf
            ranked.append((0 if lane == "idle" else 1, rtt_f, pid))
        ranked.sort(key=lambda t: (t[0], t[1], t[2]))
        return [pid for _lr, _rtt, pid in ranked[:4]]

    def _update_ewma(self, pid: str, rtt_ms: float) -> None:
        now = time.monotonic()
        with self._peers_lock:
            prev = self._ewma.get(pid)
            self._ewma[pid] = float(rtt_ms) if prev is None else 0.8 * prev + 0.2 * float(rtt_ms)
            self._ewma_last_seen[pid] = now
            if len(self._ewma) > 4096:
                oldest = min(self._ewma_last_seen, key=self._ewma_last_seen.get)
                del self._ewma_last_seen[oldest], self._ewma[oldest]

    # ---- polling and response correlation -----------------------------------

    def _proxy_inflight_count(self) -> int:
        with self._pending_lock:
            return len(self._pending)

    def _poll_loop(self) -> None:
        last_rx = 0.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            pending: bool | None = None
            try:
                pending = getattr(self.transport, "has_pending_inbox", lambda: None)()
            except Exception:
                pending = None
            if pending is False:
                self._maybe_refresh_peers_periodic(t0)
                active = self._proxy_inflight_count() > 0 or (t0 - last_rx) < 2.0
                self._stop.wait(self.poll_interval_s if active else self.idle_poll_interval_s)
                continue
            try:
                raw = _transport_read(self.transport, 64)
            except Exception as exc:
                LOGGER.warning("proxy read failed (%s)", type(exc).__name__)
                raw = []
            if raw:
                last_rx = time.monotonic()
            for sender, msg, msg_type in iter_envelope_items(raw):
                try:
                    self._handle_incoming(sender, msg, msg_type)
                except Exception:
                    LOGGER.warning("proxy dropped malformed incoming frame")
            self._maybe_refresh_peers_periodic(t0)
            if pending is True and raw:
                continue
            elapsed = time.monotonic() - t0
            self._stop.wait(max(0.0, self.poll_interval_s - elapsed))

    def _maybe_refresh_peers_periodic(self, now: float) -> None:
        if (now - self._last_peer_refresh) >= self.idle_refresh_s:
            self.refresh_peers(force=True)

    def _cleanup_loop(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            cutoff = now - max(self.timeout_s * 2.0, 120.0)
            with self._peers_lock:
                for pid, ts in list(self._ewma_last_seen.items()):
                    if ts < cutoff:
                        self._ewma_last_seen.pop(pid, None)
                        self._ewma.pop(pid, None)
            with self._pending_lock:
                stale_ids = [rid for rid, pr in self._pending.items() if now - pr.created > self.timeout_s + 30.0]
                for rid in stale_ids:
                    self._pending.pop(rid, None)
            self._stop.wait(5.0)

    @staticmethod
    def _normalize_envelope_error_category(raw_err: Any) -> str:
        """Require both ``code`` and ``category`` fail-closed for provider error envelopes."""
        if not isinstance(raw_err, Mapping):
            return ERR_WORKER_FAILED
        if "code" not in raw_err or "category" not in raw_err:
            return ERR_WORKER_FAILED
        code_raw = raw_err["code"]
        cat_raw = raw_err["category"]
        if not (isinstance(code_raw, str) and code_raw in KNOWN_ERROR_CATEGORIES):
            return ERR_WORKER_FAILED
        if not (isinstance(cat_raw, str) and cat_raw in KNOWN_ERROR_CATEGORIES):
            return ERR_WORKER_FAILED
        if code_raw == cat_raw:
            return cat_raw
        if code_raw == ERR_TRANSPORT and cat_raw == ERR_DEADLINE:
            return ERR_DEADLINE
        return ERR_WORKER_FAILED

    @staticmethod
    def _is_status_category_retryable(status: int, cat: str | None) -> bool:
        if status in (502, 504):
            return isinstance(cat, str) and cat in PRETOKEN_502_RETRYABLE_CATEGORIES
        if status == 503:
            return isinstance(cat, str) and cat in PRETOKEN_503_RETRYABLE_CATEGORIES
        return False

    def _handle_incoming(self, sender: str | None, msg: dict[str, Any], msg_type: str | None) -> None:
        req_id = _valid_req_id(msg.get("req_id"))
        if req_id is None:
            return
        from_chunk = False
        with self._pending_lock:
            pr = self._pending.get(req_id)
            if pr is None or pr.done.is_set() or sender != pr.peer_id:
                return
            if not _valid_frame(msg, self.max_frame_bytes):
                pr.retry_vetoed = True
                if msg.get("kind") == KIND_CHUNK:
                    pr.saw_chunk = True
                    pr.saw_chunk_veto = True
                return
            if msg.get("kind") == KIND_CHUNK:
                from_chunk = True
                reassembled = pr.chunks.add(sender, msg)
                pr.saw_chunk = True
                if pr.chunks.has_purges() or pr.chunks.has_rejections():
                    pr.saw_chunk_veto = True
                    pr.retry_vetoed = True
                if reassembled is None:
                    return
                if not _valid_frame(reassembled, MAX_TRACKED_BYTES_PER_REQ):
                    pr.saw_chunk_veto = True
                    pr.retry_vetoed = True
                    return
                msg = reassembled
            self._accept_response_envelope_locked(pr, req_id, sender, msg, _from_chunk=from_chunk)

    def _accept_response_envelope(
        self, req_id: str, sender: str | None, resp: Mapping[str, Any], *, _from_chunk: bool = False
    ) -> None:
        with self._pending_lock:
            pr = self._pending.get(req_id)
            if pr is None or sender != pr.peer_id or pr.done.is_set():
                return
            self._accept_response_envelope_locked(pr, req_id, sender, resp, _from_chunk=_from_chunk)

    def _accept_response_envelope_locked(
        self,
        pr: PendingRequest,
        req_id: str,
        sender: str | None,
        resp: Mapping[str, Any],
        *,
        _from_chunk: bool = False,
    ) -> None:
        invalid_env = type(resp.get("v")) is not int or resp.get("v") != 1 or resp.get("kind") != KIND_RESP or resp.get("req_id") != req_id
        status = resp.get("status")
        body = resp.get("body", "")
        done = resp.get("done", True)
        if invalid_env or type(status) is not int or not isinstance(body, str) or not isinstance(done, bool):
            pr.retry_vetoed = True
            if _from_chunk:
                pr.saw_chunk_veto = True
            return
        if "error" in resp:
            if resp["error"] is None:
                if status >= 400:
                    has_frame_err = True
                    frame_err_cat: str | None = ERR_WORKER_FAILED
                else:
                    has_frame_err = False
                    frame_err_cat = None
            else:
                has_frame_err = True
                frame_err_cat = self._normalize_envelope_error_category(resp["error"])
        else:
            has_frame_err = False
            frame_err_cat = None
        hdrs = filter_safe_headers(resp.get("headers") if isinstance(resp.get("headers"), Mapping) else None)
        if has_frame_err and frame_err_cat is not None:
            if not pr.envelope_error_present:
                pr.envelope_error_present = True
                pr.envelope_error_category = frame_err_cat
            elif (
                pr.envelope_error_category != frame_err_cat
                or pr.envelope_error_category not in PRETOKEN_RETRYABLE_CATEGORIES
            ):
                pr.envelope_error_category = (
                    pr.envelope_error_category
                    if (
                        pr.envelope_error_category is not None
                        and pr.envelope_error_category not in PRETOKEN_RETRYABLE_CATEGORIES
                    )
                    else ERR_WORKER_FAILED
                )
            if not self._is_status_category_retryable(status, frame_err_cat):
                pr.retry_vetoed = True
        if not done and status >= 400:
            if not has_frame_err or not self._is_status_category_retryable(status, frame_err_cat):
                pr.retry_vetoed = True
            if pr.first_error_status is None:
                pr.first_error_status = status
            elif pr.first_error_status != status:
                pr.retry_vetoed = True
        if pr.first_error_status is not None and pr.first_error_status != status:
            pr.retry_vetoed = True
        if (
            pr.saw_chunk_veto
            or pr.chunks.has_groups()
            or pr.chunks.has_purges()
            or pr.chunks.has_rejections()
            or (pr.saw_chunk and not _from_chunk)
        ):
            pr.saw_chunk = True
            pr.saw_chunk_veto = True
            pr.retry_vetoed = True
            if pr.latch is not None:
                pr.latch.latch()
        if _from_chunk and not done:
            pr.saw_chunk_veto = True
            pr.retry_vetoed = True
        try:
            if "body_b64" in resp:
                if body or not isinstance(resp["body_b64"], str):
                    raise ValueError
                data = base64.b64decode(resp["body_b64"], validate=True)
            else:
                data = body.encode("utf-8")
            if not 200 <= status <= 599 or 300 <= status < 400 or (pr.body and status != 200):
                raise ValueError
            if pr.first_error_status is not None and status < 400:
                raise ValueError
        except ValueError:
            pr.retry_vetoed = True
            if pr.latch is not None:
                pr.latch.latch()
            pr.response = self._make_error_envelope(req_id, 502, "invalid peer response", ERR_WORKER_FAILED)
        else:
            if 200 <= status < 300:
                pr.retry_vetoed = True
                if (data or not done) and pr.latch is not None:
                    pr.latch.latch()
            if len(pr.body) + len(data) > self.max_response_bytes:
                pr.retry_vetoed = True
                pr.response = self._make_error_envelope(req_id, 502, "provider response exceeded size limit", ERR_WORKER_FAILED)
            else:
                pr.body.extend(data)
                pr.headers.update(hdrs)
                if not done:
                    return
                pr.response = {
                    "status": status,
                    "headers": pr.headers,
                    "data": bytes(pr.body),
                    "retry_vetoed": pr.retry_vetoed,
                    "envelope_error_present": pr.envelope_error_present,
                    "envelope_error_category": pr.envelope_error_category,
                }
        pr.done.set()

    @staticmethod
    def _make_error_envelope(req_id: str, status: int, message: str, category: str) -> dict[str, Any]:
        return {
            "v": 1,
            "kind": KIND_RESP,
            "req_id": req_id,
            "status": status,
            "headers": {"content-type": "application/json"},
            "data": openai_error_body(message, "server_error", category),
            "error": {"code": category, "category": category},
        }

    # ---- outbound inference from local HTTP --------------------------------

    def handle_local_request(
        self, method: str, path: str, raw_body: bytes, headers: Mapping[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        """Handle a local client HTTP request and return (status, headers, body_bytes)."""
        try:
            m = validate_method_for_path(method, path)
        except ValueError:
            return self._http_error(405 if path in ALLOWED_FORWARD_PATHS else 404, "method or path not allowed", "invalid_request_error", ERR_INVALID)

        if m == "GET":
            if path == "/health":
                summary = self.online_peer_summary()
                body = strict_json_dumps(
                    {
                        "status": "ok",
                        "proxy": "ok",
                        "peer_mode": self.peer,
                        "peers": summary,
                        "online_peers": sum(1 for s in summary if s["online"]),
                        "privacy_warning": PRIVACY_WARNING,
                        "relay_warning": RELAY_WARNING,
                    }
                ).encode("utf-8")
                return 200, {"Content-Type": "application/json"}, body
            if path == "/v1/models":
                return self._handle_models_request(raw_body, headers)
        return self._handle_inference_request(m, path, raw_body, headers)

    def _handle_models_request(self, raw_body: bytes, headers: Mapping[str, str]) -> tuple[int, dict[str, str], bytes]:
        if self.peer == "auto":
            peers = self.refresh_peers(force=True)
            canonical = _canonicalize_peers(peers)
            model_entries: dict[str, dict[str, Any]] = {}
            now_ms = int(time.time() * 1000)
            for pid, p in canonical.items():
                if p is None:
                    continue
                ok, cap = _peer_record_eligible(
                    p,
                    pid,
                    now_ms=now_ms,
                    required_trust_tier=self.effective_max_trust_tier,
                    allow_peers=self.allow_peers if self.allow_peers else None,
                )
                if not ok:
                    continue
                for mid in _advertised_model_ids(p, cap):
                    if not mid or not _MODEL_ID_RE.match(mid):
                        continue
                    if self.model_filter and mid != self.model_filter:
                        continue
                    model_entries[mid] = {"id": mid, "object": "model"}
            data = [model_entries[k] for k in sorted(model_entries)]
            return 200, {"Content-Type": "application/json"}, strict_json_dumps({"object": "list", "data": data}).encode("utf-8")

        # Fixed peer: forward GET /v1/models to target peer.
        if self.allow_peers and self.peer not in self.allow_peers:
            return self._http_error(503, "configured peer is not allowlisted", "service_unavailable_error", ERR_UNAUTHENTICATED)
        tier_err = self._tier2_gate_error(self.peer)
        if tier_err is not None:
            return tier_err
        status, hdrs, body = self._execute_via_peer(self.peer, "GET", "/v1/models", b"", False, headers)
        return status, hdrs, body

    def _extract_model_and_stream(self, raw_body: bytes) -> tuple[str | None, bool, tuple[int, dict[str, str], bytes] | None]:
        try:
            obj = strict_json_loads(raw_body)
        except (ValueError, json.JSONDecodeError, RecursionError):
            return None, False, self._http_error(400, "request body is not valid JSON", "invalid_request_error", ERR_INVALID)
        if not isinstance(obj, dict):
            return None, False, self._http_error(400, "request body must be a JSON object", "invalid_request_error", ERR_INVALID)
        model = obj.get("model")
        model_s = model if isinstance(model, str) and model else None
        if model is not None and not isinstance(model, str):
            return None, False, self._http_error(400, "model must be a string", "invalid_request_error", ERR_INVALID)
        stream = obj.get("stream", False)
        if not isinstance(stream, bool):
            return None, False, self._http_error(400, "stream must be a boolean", "invalid_request_error", ERR_INVALID)
        return model_s, stream, None

    def _handle_inference_request(
        self, method: str, path: str, raw_body: bytes, headers: Mapping[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        if len(raw_body) > self.max_body_bytes:
            return self._http_error(413, "request body exceeds limit", "invalid_request_error", ERR_INVALID)

        model, stream, err = self._extract_model_and_stream(raw_body)
        if err is not None:
            return err
        if self.model_filter and model and model != self.model_filter:
            return self._http_error(503, "requested model is not available", "service_unavailable_error", ERR_MODEL_MISMATCH)
        if self.model_filter and model is None:
            model = self.model_filter

        candidates: list[str]
        if self.peer == "auto":
            prefix_key = extract_prefix_key(raw_body)
            candidates = self._ranked_candidates(model, set(), prefix_key=prefix_key)
            if not candidates:
                return self._http_error(503, "no online allowlisted peer advertising the requested model", "service_unavailable_error", ERR_CAPACITY)
        else:
            if self.allow_peers and self.peer not in self.allow_peers:
                return self._http_error(403, "configured peer is not allowlisted", "invalid_request_error", ERR_UNAUTHENTICATED)
            candidates = [self.peer]

        # Failover cleanly before first byte is written to the local HTTP client,
        # gated by the FirstTokenLatch so post-first-byte failures never retry.
        attempt_list = candidates[:4] if self.peer == "auto" else candidates[:1]
        last_result: tuple[int, dict[str, str], bytes] | None = None
        latch = FirstTokenLatch()
        for pid in attempt_list:
            if self._stop.is_set():
                break
            out_meta: dict[str, Any] = {}
            try:
                status, hdrs, body = self._execute_via_peer(
                    pid, method, path, raw_body, stream, headers, latch=latch, out_meta=out_meta
                )
            except NinjaP2PError as exc:
                if latch.latched:
                    return self._http_error(
                        502, "peer stream failed after first token", "server_error", ERR_WORKER_FAILED
                    )
                exc_cat = (
                    exc.category
                    if (isinstance(exc.category, str) and exc.category in KNOWN_ERROR_CATEGORIES)
                    else ERR_WORKER_FAILED
                )
                if exc_cat not in PRETOKEN_RETRYABLE_CATEGORIES:
                    return self._http_error(502, "peer request failed", "server_error", ERR_WORKER_FAILED)
                if self.peer == "auto" and pid != attempt_list[-1]:
                    continue
                return self._http_error(502, "peer request failed", "server_error", exc_cat)
            last_result = (status, hdrs, body)
            # Fail over only when nothing started on that worker (transport failure,
            # unreachable peer, or explicit capacity/not_started refusal). Never
            # replay once a real response status (200/400/401/404/500) arrived, a
            # post-execution worker failure occurred, or FirstTokenLatch latched.
            is_prestarter = False
            if not latch.latched and not out_meta.get("retry_vetoed") and status in (502, 503, 504):
                env_present = bool(out_meta.get("envelope_error_present"))
                env_cat = out_meta.get("envelope_error_category")
                try:
                    parsed_err = strict_json_loads(body)
                    code_val = (
                        parsed_err.get("error", {}).get("code")
                        if isinstance(parsed_err, dict) and isinstance(parsed_err.get("error"), dict)
                        else None
                    )
                    if isinstance(code_val, str):
                        if status in (502, 504):
                            body_ok = code_val in PRETOKEN_502_RETRYABLE_CATEGORIES
                            env_ok = (not env_present) or (
                                isinstance(env_cat, str) and env_cat in PRETOKEN_502_RETRYABLE_CATEGORIES
                            )
                            is_prestarter = body_ok and env_ok
                        elif self.peer == "auto":
                            body_ok = code_val in PRETOKEN_503_RETRYABLE_CATEGORIES
                            env_ok = (not env_present) or (
                                isinstance(env_cat, str) and env_cat in PRETOKEN_503_RETRYABLE_CATEGORIES
                            )
                            is_prestarter = body_ok and env_ok
                except (ValueError, json.JSONDecodeError):
                    is_prestarter = False

            if latch.latched:
                return status, hdrs, body
            if is_prestarter and self.peer == "auto" and pid != attempt_list[-1]:
                continue
            return status, hdrs, body

        if last_result is not None:
            return last_result
        return self._http_error(503, "no peer could serve the request", "service_unavailable_error", ERR_NOT_STARTED)

    def _execute_via_peer(
        self,
        target_peer: str,
        method: str,
        path: str,
        body_bytes: bytes,
        stream: bool,
        client_headers: Mapping[str, str],
        *,
        latch: FirstTokenLatch | None = None,
        out_meta: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        tier_err = self._tier2_gate_error(target_peer)
        if tier_err is not None:
            return tier_err
        req_id = f"r-{secrets.token_hex(16)}"
        fwd_headers = filter_safe_headers(client_headers)
        if "content-type" not in fwd_headers and method == "POST":
            fwd_headers["content-type"] = "application/json"
        env = {
            "v": 1,
            "kind": KIND_REQ,
            "req_id": req_id,
            "method": method,
            "path": path,
            "body": body_bytes.decode("utf-8"),
            "stream": bool(stream),
            "headers": fwd_headers,
            "max_response_bytes": self.max_response_bytes,
        }
        try:
            frames = encode_envelope_frames(env, self.max_frame_bytes)
        except (ValueError, TypeError):
            return self._http_error(400, "failed to encode request", "invalid_request_error", ERR_INVALID)

        pr = PendingRequest(req_id=req_id, peer_id=target_peer, created=time.monotonic(), latch=latch)
        with self._pending_lock:
            # Bound pending map size against local floods.
            if self._stop.is_set() or len(self._pending) >= self.max_inflight:
                return self._http_error(503, "too many in-flight proxy requests", "service_unavailable_error", ERR_CAPACITY)
            self._pending[req_id] = pr

        t0 = time.monotonic()
        try:
            try:
                for frame in frames:
                    if self._stop.is_set() or pr.done.is_set():
                        break
                    self.transport.dm(target_peer, frame)
            except Exception as exc:
                with self._pending_lock:
                    if not pr.done.is_set():
                        has_progress = (
                            bool(pr.body)
                            or pr.saw_chunk
                            or pr.saw_chunk_veto
                            or pr.chunks.has_groups()
                            or pr.chunks.has_purges()
                            or pr.chunks.has_rejections()
                            or pr.envelope_error_present
                            or pr.retry_vetoed
                            or (pr.latch is not None and pr.latch.latched)
                        )
                        self._pending.pop(req_id, None)
                        if has_progress:
                            if pr.latch is not None:
                                pr.latch.latch()
                            return self._http_error(502, "peer response interrupted", "server_error", ERR_WORKER_FAILED)
                        if isinstance(exc, NinjaP2PError):
                            cat = (
                                exc.category
                                if (isinstance(exc.category, str) and exc.category in KNOWN_ERROR_CATEGORIES)
                                else ERR_WORKER_FAILED
                            )
                        elif isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
                            cat = ERR_DEADLINE
                        else:
                            cat = ERR_TRANSPORT
                        if cat == ERR_CAPACITY:
                            return self._http_error(503, "peer at capacity", "service_unavailable_error", ERR_CAPACITY)
                        if cat == ERR_DEADLINE:
                            if pr.latch is not None:
                                pr.latch.latch()
                            return self._http_error(504, "timed out sending request to peer", "timeout_error", ERR_DEADLINE)
                        return self._http_error(502, "failed to send request to peer", "server_error", cat)

            # Wait in slices so stop_event can interrupt promptly.
            deadline = time.monotonic() + self.timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if pr.done.wait(min(remaining, 0.25)):
                    break
                if self._stop.is_set():
                    break

            with self._pending_lock:
                not_done = not pr.done.is_set()
                if not_done:
                    saw_partial = (
                        bool(pr.body)
                        or pr.saw_chunk
                        or pr.saw_chunk_veto
                        or pr.chunks.has_groups()
                        or pr.chunks.has_purges()
                        or pr.chunks.has_rejections()
                        or pr.envelope_error_present
                        or pr.retry_vetoed
                        or (latch is not None and latch.latched)
                    )
                    if saw_partial and latch is not None:
                        latch.latch()
                self._pending.pop(req_id, None)
            if not_done:
                if saw_partial:
                    return self._http_error(502, "peer stream interrupted after partial response", "server_error", ERR_WORKER_FAILED)
                return self._http_error(504, "timed out waiting for peer response", "timeout_error", ERR_DEADLINE)
            resp = pr.response or self._make_error_envelope(req_id, 502, "empty peer response", ERR_WORKER_FAILED)
            if out_meta is not None:
                out_meta["retry_vetoed"] = bool(pr.retry_vetoed or resp.get("retry_vetoed"))
                out_meta["envelope_error_present"] = bool(resp.get("envelope_error_present"))
                out_meta["envelope_error_category"] = resp.get("envelope_error_category")
                if not out_meta["envelope_error_present"] and "error" in resp and resp["error"] is not None:
                    out_meta["envelope_error_present"] = True
                    out_meta["envelope_error_category"] = self._normalize_envelope_error_category(resp["error"])
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        latency_ms = (time.monotonic() - t0) * 1000.0
        status = int(resp["status"])
        self._update_ewma(target_peer, latency_ms)
        out_body = resp["data"]
        hdrs = filter_safe_headers(resp.get("headers") if isinstance(resp.get("headers"), Mapping) else None)
        ct = hdrs.get("content-type", "")
        is_sse = "text/event-stream" in ct.lower()
        if stream and status == 200:
            # Emit text/event-stream when requested or content-type is event-stream.
            preview = out_body.lstrip()
            if is_sse or "application/json" not in ct.lower() or preview.startswith(b"data:"):
                hdrs["content-type"] = "text/event-stream"
                is_sse = True
        if "content-type" not in hdrs:
            hdrs["content-type"] = "text/event-stream" if is_sse and status == 200 else "application/json"

        LOGGER.info(
            "proxy resp path=%s status=%d bytes=%d latency_ms=%d",
            path, status, len(out_body), int(latency_ms),
        )
        # HTTP-ready headers (capitalized keys for BaseHTTPRequestHandler).
        http_hdrs = {"Content-Type": hdrs.get("content-type", "application/json")}
        for k, v in hdrs.items():
            if k in ("x-request-id",) or k.startswith("x-arcane-"):
                http_hdrs[k] = v
        return status, http_hdrs, out_body

    @staticmethod
    def _http_error(status: int, message: str, err_type: str, code: str) -> tuple[int, dict[str, str], bytes]:
        return status, {"Content-Type": "application/json"}, openai_error_body(message, err_type, code)


class _ProxyRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ArcaneP2PBridge/1.0"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress BaseHTTPRequestHandler default logging (it logs raw request line
        # and client addresses); bridge emits only structured metadata logs.
        return

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self._bridge().timeout_s)

    def _bridge(self) -> ProxyBridge:
        return self.server.proxy  # type: ignore[attr-defined]

    def _dispatch(self, method: str) -> None:
        bridge = self._bridge()
        # BaseHTTPRequestHandler normalizes leading double slashes. Validate
        # the original request-target, including empty query/fragment markers.
        path = self.requestline.split()[1]
        if "?" in path or "#" in path:
            self._send_tuple(bridge._http_error(400, "invalid request target", "invalid_request_error", ERR_INVALID))
            return
        if path == "/v1/p2p/peers":
            if method != "GET":
                self._send_tuple(bridge._http_error(405, "method not allowed", "invalid_request_error", ERR_INVALID))
            else:
                self._send_tuple(bridge.peer_introspection())
            return
        if path not in ALLOWED_FORWARD_PATHS:
            self._send_tuple(bridge._http_error(404, "path not allowed", "invalid_request_error", ERR_INVALID))
            return
        if method not in PATH_METHODS[path]:
            self._send_tuple(bridge._http_error(405, "method not allowed", "invalid_request_error", ERR_INVALID))
            return
        if ("Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers
                or len(self.headers.get_all("Content-Length", [])) > 1):
            self._send_tuple(bridge._http_error(400, "unsupported request framing", "invalid_request_error", ERR_INVALID))
            return

        length_s = self.headers.get("Content-Length")
        length = 0
        if length_s is not None:
            try:
                if not re.fullmatch("[0-9]+", length_s):
                    raise ValueError
                length = int(length_s)
            except ValueError:
                self._send_tuple(bridge._http_error(400, "invalid Content-Length", "invalid_request_error", ERR_INVALID))
                return
        if length < 0 or length > bridge.max_body_bytes:
            self._send_tuple(bridge._http_error(413, "request body exceeds limit", "invalid_request_error", ERR_INVALID))
            return
        raw = self.rfile.read(length) if length else b""
        if len(raw) != length:
            self._send_tuple(bridge._http_error(400, "incomplete request body", "invalid_request_error", ERR_INVALID))
            return
        headers = filter_safe_headers(self.headers.items())
        result = bridge.handle_local_request(method, path, raw, headers)
        self._send_tuple(result)

    def _send_tuple(self, result: tuple[int, dict[str, str], bytes]) -> None:
        status, headers, body = result
        self.send_response(int(status))
        sent_ct = False
        for k, v in headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP_HEADERS:
                continue
            if lk == "content-type":
                sent_ct = True
            self.send_header(k, v)
        if not sent_ct:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            ctype = next((str(v) for k, v in headers.items() if k.lower() == "content-type"), "")
            if "text/event-stream" in ctype.lower():
                start = 0
                while True:
                    idx = body.find(b"\n\n", start)
                    if idx == -1:
                        break
                    self.wfile.write(body[start:idx + 2])
                    self.wfile.flush()
                    start = idx + 2
                if start < len(body):
                    self.wfile.write(body[start:])
            else:
                self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_tuple(self._bridge()._http_error(405, "method not allowed", "invalid_request_error", ERR_INVALID))


class ProxyHTTPServer(http.server.ThreadingHTTPServer):
    """HTTP server bound strictly to a validated literal loopback address."""

    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: socket.socket, client_address: Any) -> None:
        # Never print tracebacks containing raw HTTP input.
        LOGGER.warning("proxy HTTP request failed")

    def __init__(self, server_address: tuple[str, int] | str, proxy: ProxyBridge) -> None:
        self.proxy = proxy
        if isinstance(server_address, str):
            host, port = validate_loopback_bind(server_address)
        else:
            host = str(server_address[0])
            port = int(server_address[1])
            if host not in ("127.0.0.1", "::1"):
                # Allow constructor callers passing 127.0.0.1 only (never wildcard/LAN).
                host = _resolve_loopback_literal(host.lower(), port)
        if ":" in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), _ProxyRequestHandler)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _positive_int(value: str) -> int:
    iv = int(value)
    if iv <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return iv


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Arcane <-> ninja-p2p inference bridge (loopback-only)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="provider mode: serve local Arcane over P2P")
    mode.add_argument("--proxy", action="store_true", help="client proxy mode: expose local OpenAI-compatible HTTP proxy")

    p.add_argument("--arcane-url", default="http://127.0.0.1:8080", help="loopback Arcane base URL (provider)")
    p.add_argument("--allow-any-room-peer", action="store_true", help="provider: allow any room peer (explicit opt-in)")
    p.add_argument("--max-inflight", type=_positive_int, default=DEFAULT_MAX_INFLIGHT)
    p.add_argument("--idle-refresh-s", type=float, default=15.0)
    p.add_argument("--api-token-env", default=None, help="env var holding local Arcane bearer token (never sent over P2P)")
    p.add_argument("--listen", default="127.0.0.1:8081", help="proxy listen HOST:PORT (loopback only)")
    p.add_argument("--peer", default="auto", help="target peer id or 'auto' (proxy)")
    p.add_argument("--timeout-s", type=float, default=120.0, help="proxy per-request timeout seconds")
    p.add_argument("--model-filter", default=None, help="restrict proxy routing/advertised models to this model")
    p.add_argument("--gpu", default="arcane-xpu", help="provider GPU label advertised in work state")
    p.add_argument(
        "--accept-tier2-privacy-warning",
        action="store_true",
        default=False,
        help="explicitly opt in to trust_tier 2 (public opt-in) peers and their plaintext privacy risk",
    )

    # Attach common options directly so callers can mix flags freely.
    common_opts = [
        (("--env-file",), {"required": True, "help": "dotenv file providing NINJA_ROOM / NINJA_PASSWORD"}),
        (("--id",), {"required": True, "help": "this bridge's ninja-p2p peer id"}),
        (("--ninja-p2p-bin",), {"default": "ninja-p2p", "help": "ninja-p2p binary path/name"}),
        (("--state-dir",), {"default": None, "help": "isolated ninja-p2p state dir"}),
        (("--zero-archive",), {"action": argparse.BooleanOptionalAction, "default": True, "help": "purge archived P2P messages on read/stop (default: on; --no-zero-archive opts out)"}),
        (("--allow-peer",), {"action": "append", "default": None, "help": "allowlisted peer id (repeatable)"}),
        (("--max-body-bytes",), {"type": _positive_int, "default": DEFAULT_MAX_BODY_BYTES}),
        (("--max-response-bytes",), {"type": _positive_int, "default": DEFAULT_MAX_RESPONSE_BYTES}),
        (("--max-frame-bytes",), {"type": _positive_int, "default": DEFAULT_MAX_FRAME_BYTES}),
    ]
    for flags, kw in common_opts:
        p.add_argument(*flags, **kw)
    return p


def _load_bridge_env(env_file: str) -> dict[str, str]:
    env = parse_env_file(env_file)
    merged = dict(os.environ)
    # Env file supplies room/password defaults without clobbering explicit process env if present.
    for k in ("NINJA_ROOM", "NINJA_PASSWORD"):
        if k in env and k not in merged:
            merged[k] = env[k]
    if "NINJA_ROOM" not in merged or not merged["NINJA_ROOM"]:
        raise ValueError("NINJA_ROOM is required (provide it via --env-file or environment)")
    return merged


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    LOGGER.warning("%s", PRIVACY_WARNING)
    LOGGER.warning("%s", RELAY_WARNING)

    try:
        transport_env = _load_bridge_env(args.env_file)
    except ValueError:
        LOGGER.error("invalid bridge environment")
        return 2
    except OSError:
        LOGGER.error("unable to read --env-file")
        return 2

    try:
        if args.serve:
            # Fail closed: require explicit allowlist or explicit --allow-any-room-peer.
            if not args.allow_peer and not args.allow_any_room_peer:
                parser.error("provider mode requires --allow-peer <id> (repeatable) or explicit --allow-any-room-peer")
            if args.max_frame_bytes >= 65536 or args.max_frame_bytes < 1024:
                parser.error("--max-frame-bytes must be between 1024 and 65535")
            bridge = ProviderBridge(
                arcane_url=args.arcane_url,
                peer_id=args.id,
                allow_peers=args.allow_peer or (),
                allow_any_room_peer=args.allow_any_room_peer,
                max_body_bytes=args.max_body_bytes,
                max_response_bytes=args.max_response_bytes,
                max_inflight=args.max_inflight,
                idle_refresh_s=args.idle_refresh_s,
                state_dir=args.state_dir,
                api_token_env=args.api_token_env,
                max_frame_bytes=args.max_frame_bytes,
                ninja_p2p_bin=args.ninja_p2p_bin,
                transport_env=transport_env,
                gpu=args.gpu,
                zero_archive=args.zero_archive,
            )
            bridge.serve_forever()
            return 0

        # Proxy mode.
        validate_loopback_bind(args.listen)
        if args.max_frame_bytes >= 65536 or args.max_frame_bytes < 1024:
            parser.error("--max-frame-bytes must be between 1024 and 65535")
        pbridge = ProxyBridge(
            listen=args.listen,
            peer=args.peer,
            peer_id=args.id,
            timeout_s=args.timeout_s,
            model_filter=args.model_filter,
            max_inflight=args.max_inflight,
            max_body_bytes=args.max_body_bytes,
            max_response_bytes=args.max_response_bytes,
            state_dir=args.state_dir,
            allow_peers=args.allow_peer or (),
            max_frame_bytes=args.max_frame_bytes,
            ninja_p2p_bin=args.ninja_p2p_bin,
            transport_env=transport_env,
            zero_archive=args.zero_archive,
            accept_tier2_privacy_warning=args.accept_tier2_privacy_warning,
        )
        pbridge.serve_forever()
        return 0
    except (NinjaP2PError, OSError, ValueError):
        LOGGER.error("invalid configuration or bridge startup failure")
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
