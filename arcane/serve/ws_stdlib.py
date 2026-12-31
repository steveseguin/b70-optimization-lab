"""Minimal RFC 6455 WebSocket server, loopback client and reverse proxy. Python stdlib only.

One thread at a time calls WebSocket.recv(). Any thread may send. Each connection has one writer thread, which takes
messages from a bounded queue: a peer that stops reading gets its connection closed, it never grows our memory.
Plain ws:// only (loopback, or behind a TLS terminator). No extensions, so any RSV bit is an error.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import hashlib
import hmac
import os
import selectors
import socket
import struct
import threading
import time
from collections import deque
from contextlib import suppress
from typing import Any, Callable, Iterable, NamedTuple
from urllib.parse import urlsplit

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
CONT, TEXT, BINARY, CLOSE, PING, PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
MAX_FRAME_BYTES = 256 * 1024
MAX_MESSAGE_BYTES = 2 * 1024 * 1024
VIDEO_MAX_FRAME_BYTES = 12 * 1024 * 1024
VIDEO_MAX_MESSAGE_BYTES = 12 * 1024 * 1024
MAX_FRAGMENTS = 4096  # per message: empty ones cost memory without counting as bytes
TOKEN_PREFIXES = ("openai-insecure-api-key.", "arcane-token.")
_MAX_HEAD_BYTES = 64 * 1024


class WsClosed(ConnectionError):
    """The connection is closed or closing. code is the first cause, from either side (1006: no Close frame)."""

    def __init__(self, code: int = 1006, reason: str = "") -> None:
        super().__init__(f"websocket closed ({code}) {reason}".rstrip())
        self.code, self.reason = code, reason


class HandshakeError(ConnectionError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class StopEvent(threading.Event):
    """An Event that calls back on set(), so that blocked sockets wake at once and nothing has to poll it."""

    def __init__(self) -> None:
        super().__init__()
        self._callbacks: list[Callable[[], None]] = []
        self._callbacks_lock = threading.Lock()

    def add_callback(self, fn: Callable[[], None]) -> None:
        with self._callbacks_lock:
            if not self.is_set():
                self._callbacks.append(fn)
                return
        fn()

    def remove_callback(self, fn: Callable[[], None]) -> None:
        with self._callbacks_lock, suppress(ValueError):
            self._callbacks.remove(fn)

    def set(self) -> None:
        with self._callbacks_lock:
            super().set()
            callbacks, self._callbacks = self._callbacks, []
        for fn in callbacks:
            fn()


# Frames ------------------------------------------------------------------------------------------------------

def apply_mask(data: bytes, key: bytes) -> bytes:
    n = len(data)
    pad = (key * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "little") ^ int.from_bytes(pad, "little")).to_bytes(n, "little")


def encode_frame(opcode: int, payload: bytes = b"", *, fin: bool = True, mask: bool = False) -> bytes:
    n, bit = len(payload), 0x80 if mask else 0
    head = bytes([(0x80 if fin else 0) | opcode])
    if n < 126:
        head += bytes([bit | n])
    elif n < 1 << 16:
        head += struct.pack("!BH", bit | 126, n)
    else:
        head += struct.pack("!BQ", bit | 127, n)
    if not mask:
        return head + payload
    key = os.urandom(4)
    return head + key + apply_mask(payload, key)


def _sendable(code: int) -> bool:
    """Whether a close code may appear on the wire (RFC 6455 7.4): not 1004, 1005, 1006 or 1015."""
    return code in (*range(1000, 1004), *range(1007, 1015)) or 3000 <= code < 5000


class FrameParser:
    """Sans-IO receiver: feed() bytes, then next() until None. Raises WsClosed with the code to fail with."""

    def __init__(self, *, require_mask: bool, max_frame_bytes: int = MAX_FRAME_BYTES,
                 max_message_bytes: int = MAX_MESSAGE_BYTES) -> None:
        if max_frame_bytes <= 0 or max_message_bytes <= 0:
            raise ValueError("max_frame_bytes and max_message_bytes must be positive")
        self._require_mask, self._max_frame, self._max_message = require_mask, max_frame_bytes, max_message_bytes
        self._buf = bytearray()
        self._opcode = 0  # of the unfinished message, 0 if none
        self._parts: list[Any] = []
        self._size = 0
        self._utf8: Any = None

    def feed(self, data: bytes) -> None:
        self._buf += data

    def next(self) -> tuple[int, Any] | None:
        """(TEXT, str), (BINARY | PING | PONG, bytes) or (CLOSE, (code, reason)); None when more bytes are needed."""
        while (frame := self._frame()) is not None:
            fin, opcode, payload = frame
            if opcode == CLOSE:
                return CLOSE, self._close_payload(payload)
            if opcode >= CLOSE:
                return opcode, payload
            if opcode != CONT:
                self._opcode, self._parts, self._size = opcode, [], 0
                self._utf8 = codecs.getincrementaldecoder("utf-8")() if opcode == TEXT else None
            self._size += len(payload)
            if len(self._parts) >= MAX_FRAGMENTS:
                raise WsClosed(1009, "too many fragments")
            try:
                self._parts.append(self._utf8.decode(payload, fin) if self._utf8 else payload)
            except UnicodeDecodeError:
                raise WsClosed(1007, "invalid UTF-8") from None
            if fin:
                opcode, parts, self._opcode, self._parts = self._opcode, self._parts, 0, []
                return opcode, ("" if opcode == TEXT else b"").join(parts)
        return None

    def _frame(self) -> tuple[bool, int, bytes] | None:
        buf = self._buf
        if len(buf) < 2:
            return None
        fin, opcode, masked, n = bool(buf[0] & 0x80), buf[0] & 0x0F, bool(buf[1] & 0x80), buf[1] & 0x7F
        if buf[0] & 0x70:
            raise WsClosed(1002, "RSV bits set")
        if opcode not in (CONT, TEXT, BINARY, CLOSE, PING, PONG):
            raise WsClosed(1002, "reserved opcode")
        if masked != self._require_mask:
            raise WsClosed(1002, "client frames must be masked" if self._require_mask else "masked server frame")
        if opcode >= CLOSE and (not fin or n > 125):
            raise WsClosed(1002, "fragmented or oversized control frame")
        if opcode < CLOSE and (opcode == CONT) != bool(self._opcode):
            raise WsClosed(1002, "unexpected continuation" if opcode == CONT else "message inside a message")
        pos = 2
        if n >= 126:
            pos, shortest = (4, 126) if n == 126 else (10, 1 << 16)
            if len(buf) < pos:
                return None
            n = int.from_bytes(buf[2:pos], "big")
            if n >> 63 or n < shortest:
                raise WsClosed(1002, "invalid length encoding")
        if opcode < CLOSE and (n > self._max_frame or n + (self._size if opcode == CONT else 0) > self._max_message):
            raise WsClosed(1009, "message too big")
        body = pos + (4 if masked else 0)
        if len(buf) < body + n:
            return None
        payload = bytes(buf[body:body + n])
        if masked:
            payload = apply_mask(payload, bytes(buf[pos:body]))
        del buf[:body + n]
        return fin, opcode, payload

    @staticmethod
    def _close_payload(payload: bytes) -> tuple[int, str]:
        if not payload:
            return 1005, ""
        code = int.from_bytes(payload[:2], "big")
        if len(payload) == 1 or not _sendable(code):
            raise WsClosed(1002, "invalid close code")
        try:
            return code, payload[2:].decode("utf-8")
        except UnicodeDecodeError:
            raise WsClosed(1007, "invalid UTF-8 in close reason") from None


# Connection --------------------------------------------------------------------------------------------------

class _Out(NamedTuple):
    data: bytes
    tag: str | None
    on_dequeue: Callable[[], None] | None


class WebSocket:
    """An upgraded connection. Owns the socket and one writer thread; close() releases both."""

    def __init__(self, sock: socket.socket, *, client: bool = False, protocol: str | None = None, initial: bytes = b"",
                 max_frame_bytes: int = MAX_FRAME_BYTES, max_message_bytes: int = MAX_MESSAGE_BYTES,
                 max_queue: int = 8, send_timeout: float = 5.0, stop_event: StopEvent | None = None) -> None:
        if stop_event is not None and not hasattr(stop_event, "add_callback"):
            raise TypeError("stop_event must be a ws_stdlib.StopEvent: a plain Event cannot wake a blocked socket")
        if max_frame_bytes <= 0 or max_message_bytes <= 0:
            raise ValueError("max_frame_bytes and max_message_bytes must be positive")
        self.protocol, self.max_queue, self.send_timeout = protocol, max_queue, send_timeout
        self.max_frame_bytes, self.max_message_bytes = max_frame_bytes, max_message_bytes
        self.close_code: int | None = None
        self.close_reason = ""
        self.last_rx = time.monotonic()
        # Servers raising inbound max_frame_bytes (e.g. 12 MiB video) still keep outbound frames <= 256 KiB
        # so default-limit clients can always read server events cleanly.
        self._sock, self._client = sock, client
        self._max_frame = max_frame_bytes if client else min(max_frame_bytes, MAX_FRAME_BYTES)
        self._parser = FrameParser(require_mask=not client, max_frame_bytes=max_frame_bytes,
                                   max_message_bytes=max_message_bytes)
        self._parser.feed(initial)
        self._cond = threading.Condition()  # guards everything below
        self._out: deque[_Out] = deque()
        self._sending: str | None = None    # tag of the message the writer has taken but not written completely
        self._pong: bytes | None = None     # only the latest Ping needs an answer (RFC 6455 5.5.3)
        self._close_frame: bytes | None = None
        self._dead = self._stopped = False
        self._read_lock = threading.Lock()
        self._peer_done = threading.Event()  # Close or EOF received
        sock.setblocking(False)
        with suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # WinSock shutdown() does not reliably wake another thread's select().
        # Each end sees EOF when its peer shuts down writing. Wake the reader
        # on stop(), both waiters on abort, and keep descriptors until joined.
        self._wake = socket.socketpair() if os.name == "nt" else None
        self._writer = threading.Thread(target=self._write_loop, name="ws-writer", daemon=True)
        self._writer.start()
        self._stop_event = stop_event
        if stop_event is not None:
            stop_event.add_callback(self.stop)

    # Sending

    def send(self, message: str | bytes, *, tag: str | None = None, reserve: int = 0, timeout: float | None = None,
             guard: Callable[[], bool] | None = None, on_dequeue: Callable[[], None] | None = None) -> bool:
        """Queue one message, waiting up to timeout for room; no room by then closes the connection.

        reserve admits that many messages beyond max_queue. guard is checked atomically with queueing, and False
        from it drops the message (returns False). on_dequeue runs when the writer takes the message, after which
        drop_queued() can no longer recall it; it runs under the queue lock and must not block.
        """
        text = isinstance(message, str)
        payload = message.encode("utf-8") if text else bytes(message)
        frames, opcode = [], TEXT if text else BINARY
        for pos in range(0, len(payload) or 1, self._max_frame):
            end = pos + self._max_frame
            frames.append(encode_frame(opcode, payload[pos:end], fin=end >= len(payload), mask=self._client))
            opcode = CONT
        deadline = time.monotonic() + (self.send_timeout if timeout is None else timeout)
        with self._cond:
            while True:
                if self._dead or self._close_frame is not None:
                    raise self._closed()
                if guard is not None and not guard():
                    return False
                if len(self._out) < self.max_queue + reserve:
                    self._out.append(_Out(b"".join(frames), tag, on_dequeue))
                    self._cond.notify_all()
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
        self._abort(1008, "slow reader")
        raise self._closed()

    def drop_queued(self, tag: str) -> int:
        """Recall the queued messages with this tag that the writer has not taken yet."""
        with self._cond:
            kept = [item for item in self._out if item.tag != tag]
            dropped = len(self._out) - len(kept)
            self._out = deque(kept)
            self._cond.notify_all()  # also wakes senders, whose guard may have changed
        return dropped

    def drain(self, tag: str, guard: Callable[[], bool]) -> bool:
        """Wait until every queued message with this tag has been written to the socket completely.

        False if guard turns false first (whoever changes it must call drop_queued() after), or if the connection
        closes. Needs no timeout: a writer that makes no progress for send_timeout closes the connection.
        """
        with self._cond:
            while True:
                if self.closing or not guard():
                    return False
                if self._sending != tag and not any(item.tag == tag for item in self._out):
                    return True
                self._cond.wait()

    def queued(self) -> int:
        with self._cond:
            return len(self._out)

    @property
    def closing(self) -> bool:
        return self._dead or self._stopped or self._close_frame is not None

    def ping(self, payload: bytes = b"") -> None:
        with self._cond:
            if not self._dead and self._close_frame is None and len(self._out) < self.max_queue:
                self._out.append(_Out(encode_frame(PING, payload[:125], mask=self._client), None, None))
                self._cond.notify_all()

    def _write_loop(self) -> None:
        with selectors.DefaultSelector() as sel:
            sel.register(self._sock, selectors.EVENT_WRITE)
            if self._wake:
                sel.register(self._wake[1], selectors.EVENT_READ)
            while True:
                with self._cond:
                    if self._sending is not None:  # written; when the connection is lost instead, drain() sees that
                        self._sending = None
                        self._cond.notify_all()
                    while not (self._dead or self._out or self._pong is not None or self._close_frame is not None):
                        self._cond.wait()
                    if self._dead:
                        return
                    last = False
                    if self._pong is not None:
                        data, self._pong = self._pong, None
                    elif self._out:
                        data, self._sending, on_dequeue = self._out.popleft()
                        if on_dequeue is not None:
                            on_dequeue()
                        self._cond.notify_all()
                    else:
                        data, last = self._close_frame, True
                view = memoryview(data)
                while view:
                    try:
                        view = view[self._sock.send(view):]
                    except BlockingIOError:
                        if not sel.select(self.send_timeout):
                            return self._abort(1008, "slow reader")
                        if self._wake and self._dead:
                            return
                    except OSError:
                        return self._abort(1006, "connection lost")
                if last:
                    with suppress(OSError):
                        self._sock.shutdown(socket.SHUT_WR)
                    return

    # Receiving

    def recv(self, timeout: float | None = None) -> str | bytes:
        """The next message. Raises TimeoutError, or WsClosed once the connection is closed by either side."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._read_lock:
            return self._recv(deadline)

    def _recv(self, deadline: float | None) -> str | bytes:
        with selectors.DefaultSelector() as sel:
            if self._sock.fileno() < 0:
                raise self._closed()
            sel.register(self._sock, selectors.EVENT_READ)
            if self._wake:
                sel.register(self._wake[0], selectors.EVENT_READ)
            while True:
                if self._stopped or self._peer_done.is_set():
                    raise self._closed()
                try:
                    event = self._parser.next()
                except WsClosed as exc:
                    self._peer_done.set()  # nothing after a protocol error can be trusted
                    self._queue_close(exc.code, exc.reason, prompt=True)
                    raise
                if event is None:
                    self._fill(sel, deadline)
                    continue
                opcode, value = event
                if opcode == CLOSE:
                    self._peer_done.set()
                    self._queue_close(*value, prompt=True)
                elif opcode == PING:
                    with self._cond:
                        self._pong = encode_frame(PONG, value, mask=self._client)
                        self._cond.notify_all()
                elif opcode != PONG and self._close_frame is None:
                    return value

    def _fill(self, sel: selectors.BaseSelector, deadline: float | None) -> None:
        if not sel.select(None if deadline is None else max(0.0, deadline - time.monotonic())):
            raise TimeoutError("no websocket message")
        if self._wake and (self._stopped or self._dead):
            raise self._closed()
        try:
            data = self._sock.recv(65536)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if data:
            self.last_rx = time.monotonic()
            self._parser.feed(data)
        elif not self._stopped:
            self._peer_done.set()
            self._abort(1006, "connection lost")

    # Closing

    def _closed(self) -> WsClosed:
        return WsClosed(self.close_code or 1006, self.close_reason)

    def start_close(self, code: int | None = 1000, reason: str = "") -> None:
        """Queue a Close frame behind the queued messages. Does not block. The first call wins.

        A code of None sends no status. ValueError for a code that must not be sent, unless already closing.
        """
        self._queue_close(1005 if code is None else code, reason, checked=code is not None)

    def _queue_close(self, code: int, reason: str, *, prompt: bool = False, checked: bool = False) -> None:
        """prompt answers the peer's Close or a protocol error: the backlog is dropped, as nobody will read it."""
        with self._cond:
            if prompt:
                self._out.clear()
                self._cond.notify_all()
            if self._dead or self._close_frame is not None:
                return
            if checked and not _sendable(code):
                raise ValueError(f"close code {code} cannot be sent")
            self.close_code, self.close_reason = code, reason
            payload = b"" if code == 1005 else (struct.pack("!H", code)
                                                + reason.encode("utf-8")[:123].decode("utf-8", "ignore").encode())
            self._close_frame = encode_frame(CLOSE, payload, mask=self._client)
            self._cond.notify_all()

    def stop(self, code: int = 1001, reason: str = "going away") -> None:
        """start_close(), and also end a blocked recv() now instead of at the peer's Close. Does not block."""
        self.start_close(code, reason)
        self._stopped = True
        if self._wake:
            with suppress(OSError):
                self._wake[1].shutdown(socket.SHUT_WR)
        with suppress(OSError):
            self._sock.shutdown(socket.SHUT_RD)

    def _abort(self, code: int, reason: str) -> None:
        with self._cond:
            if self._dead:
                return
            if self.close_code is None:
                self.close_code, self.close_reason = code, reason
            self._dead = True
            self._out.clear()
            self._cond.notify_all()
        if self._wake:
            for wake in self._wake:
                with suppress(OSError):
                    wake.shutdown(socket.SHUT_WR)
        with suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)

    def close(self, code: int | None = 1000, reason: str = "", timeout: float = 1.0) -> None:
        """Close handshake bounded by timeout, then release the socket and the writer thread. Idempotent."""
        deadline = time.monotonic() + timeout
        self.start_close(code, reason)
        self._writer.join(timeout)
        while not (self._peer_done.is_set() or self._stopped or self._dead):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if not self._read_lock.acquire(blocking=False):  # another thread is in recv() and will see the Close
                self._peer_done.wait(remaining)
                continue
            try:
                with suppress(WsClosed, TimeoutError):
                    self._recv(deadline)
            finally:
                self._read_lock.release()
        self._abort(1006, reason)  # start_close() has recorded the code
        self._writer.join()
        if self._stop_event is not None:
            self._stop_event.remove_callback(self.stop)
        with self._read_lock:
            self._sock.close()
            if self._wake:
                for wake in self._wake:
                    wake.close()

    def __enter__(self) -> WebSocket:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# Handshake ---------------------------------------------------------------------------------------------------

def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")


def _tokens(value: str | None) -> list[str]:
    return [token.strip() for token in (value or "").split(",") if token.strip()]


def negotiate_protocol(offered: str | None, supported: Iterable[str]) -> tuple[str | None, str | None]:
    """(selected subprotocol, auth token) from a Sec-WebSocket-Protocol header. The token is never selected.

    Browsers can only send credentials as an offered subprotocol. They also reject a response that selects none,
    so a browser has to offer a real one ("realtime") next to its token.
    """
    offers, supported, token = _tokens(offered), set(supported), None
    for offer in offers:
        prefix = next((p for p in TOKEN_PREFIXES if offer.startswith(p)), None)
        if prefix and token is None:
            token = offer[len(prefix):] or None
    return next((o for o in offers if o in supported and not o.startswith(TOKEN_PREFIXES)), None), token


def token_matches(given: str | None, expected: str) -> bool:
    return given is not None and hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def check_upgrade(method: str, headers: Any, http_version: str = "HTTP/1.1") -> str:
    """Validate an opening handshake (RFC 6455 4.2.1) and return the client's key."""
    if method != "GET":
        raise HandshakeError(405, "WebSocket upgrade must be a GET")
    if http_version != "HTTP/1.1":
        raise HandshakeError(400, "WebSocket upgrade needs HTTP/1.1")
    for name in ("Host", "Origin", "Authorization", "Sec-WebSocket-Key", "Sec-WebSocket-Version"):
        if len(headers.get_all(name) or ()) > 1:
            raise HandshakeError(400, f"Duplicate {name} header")
    if not (headers.get("Host") or "").strip():
        raise HandshakeError(400, "Missing Host header")
    for name, token in (("Upgrade", "websocket"), ("Connection", "upgrade")):  # lists, maybe over several lines
        if token not in [t.lower() for t in _tokens(", ".join(headers.get_all(name) or ()))]:
            raise HandshakeError(426, "Expected a WebSocket upgrade")
    if (headers.get("Sec-WebSocket-Version") or "").strip() != "13":
        raise HandshakeError(426, "Unsupported WebSocket version")
    key = (headers.get("Sec-WebSocket-Key") or "").strip()
    try:
        valid = len(base64.b64decode(key, validate=True)) == 16
    except (binascii.Error, ValueError):
        valid = False
    if not valid:
        raise HandshakeError(400, "Invalid Sec-WebSocket-Key")
    return key


def _same_origin(origin: str, host: str) -> bool:
    try:
        parts = urlsplit(origin)
        return parts.scheme in ("http", "https") and parts.netloc.lower() == host.strip().lower()
    except ValueError:
        return False


def ws_upgrade(handler: Any, *, protocols: Iterable[str] = (), authorize: Callable[[str | None], bool] | None = None,
               allow_origin: Callable[[str], bool] | None = None, **options: Any) -> WebSocket | None:
    """Upgrade an http.server request handler's GET. On refusal, answers the HTTP error and returns None.

    authorize gets the subprotocol token, else the Bearer token, else None. Browsers do not apply CORS to WebSockets,
    so a cross-origin page is refused unless allow_origin(origin) accepts it.
    """
    headers, handler.close_connection = handler.headers, True
    try:
        key = check_upgrade(handler.command, headers, handler.request_version)
        origin = headers.get("Origin")
        if (origin is not None and not _same_origin(origin, headers["Host"])
                and not (allow_origin is not None and allow_origin(origin))):
            raise HandshakeError(403, "Origin not allowed")
        protocol, token = negotiate_protocol(", ".join(headers.get_all("Sec-WebSocket-Protocol") or ()), protocols)
        scheme, _, bearer = (headers.get("Authorization") or "").partition(" ")
        if token is None and scheme.lower() == "bearer":
            token = bearer.strip() or None
        if authorize is not None and not authorize(token):
            raise HandshakeError(401, "Unauthorized")
    except HandshakeError as exc:
        body = str(exc).encode()
        extra = "Sec-WebSocket-Version: 13\r\n" if exc.status == 426 else ""
        handler.wfile.write((f"HTTP/1.1 {exc.status} Refused\r\n{extra}Content-Type: text/plain\r\n"
                             f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body)
        return None
    handler.wfile.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         f"Sec-WebSocket-Accept: {accept_key(key)}\r\n"
                         + (f"Sec-WebSocket-Protocol: {protocol}\r\n" if protocol else "") + "\r\n").encode("ascii"))
    handler.wfile.flush()
    # rfile may already hold the client's first frames. On a nonblocking socket peek() returns just those.
    handler.connection.setblocking(False)
    return WebSocket(handler.connection, protocol=protocol, initial=handler.rfile.peek(), **options)


def ws_connect(url: str, *, protocols: Iterable[str] = (), headers: dict[str, str] | None = None,
               timeout: float = 5.0, **options: Any) -> WebSocket:
    """Open a ws:// client connection. Raises HandshakeError or another OSError."""
    parts, protocols = urlsplit(url), list(protocols)
    if parts.scheme != "ws" or not parts.hostname:
        raise ValueError("ws_connect needs a ws:// URL")
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    lines = {"Host": parts.netloc.rpartition("@")[2], "Upgrade": "websocket", "Connection": "Upgrade",
             "Sec-WebSocket-Key": key, "Sec-WebSocket-Version": "13", **(headers or {})}
    if protocols:
        lines["Sec-WebSocket-Protocol"] = ", ".join(protocols)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    request = [f"GET {target} HTTP/1.1", *(f"{name}: {value}" for name, value in lines.items())]
    if any(ord(c) < 32 or ord(c) == 127 for line in request for c in line):
        raise ValueError("control character in the WebSocket request")
    deadline = time.monotonic() + timeout
    sock = socket.create_connection((parts.hostname, parts.port or 80), timeout)
    try:
        sock.sendall("\r\n".join([*request, "", ""]).encode("latin-1"))
        head = b""
        while b"\r\n\r\n" not in head:
            sock.settimeout(max(0.001, deadline - time.monotonic()))
            data = sock.recv(4096)
            if not data or len(head) > _MAX_HEAD_BYTES:
                raise HandshakeError(502, "incomplete WebSocket handshake response")
            head += data
        head, _, rest = head.partition(b"\r\n\r\n")
        status, *fields = head.decode("latin-1").split("\r\n")
        reply: dict[str, str] = {}
        for name, _, value in (f.partition(":") for f in fields):
            name, value = name.strip().lower(), value.strip()
            if name in reply and name in ("sec-websocket-accept", "sec-websocket-protocol"):
                raise HandshakeError(502, f"duplicate {name} in the WebSocket handshake response")
            reply[name] = f"{reply[name]}, {value}" if name in reply else value
        code = status.split(" ")[1] if status.startswith("HTTP/1.1 ") else ""
        if code != "101":
            raise HandshakeError(int(code) if code.isdigit() else 502, f"WebSocket upgrade refused: {status[:200]}")
        protocol = reply.get("sec-websocket-protocol")
        if (reply.get("upgrade", "").lower() != "websocket"
                or "upgrade" not in [t.lower() for t in _tokens(reply.get("connection"))]
                or not hmac.compare_digest(reply.get("sec-websocket-accept", "").encode("latin-1"),
                                           accept_key(key).encode("ascii"))
                or (protocol is not None and protocol not in protocols) or "sec-websocket-extensions" in reply):
            raise HandshakeError(502, "invalid WebSocket handshake response")
        return WebSocket(sock, client=True, protocol=protocol, initial=rest, **options)
    except BaseException:
        sock.close()
        raise


def ws_reverse_proxy(client: WebSocket, upstream: WebSocket | str, *, keepalive_s: float = 5.0,
                     idle_timeout_s: float = 30.0, **connect_options: Any) -> tuple[int, str]:
    """Relay messages both ways until either side closes, then close the other alike. Returns (code, reason).

    Blocks, and leaves both connections closed. Neither the client's headers nor its token reach the upstream.
    A side that hears nothing for keepalive_s gets a Ping: arcane-voice drops a stream after 15 s without a frame.
    So does a silent client, and one that sends nothing for idle_timeout_s, not even a Pong, is gone.
    """
    if isinstance(upstream, str):
        try:
            upstream = ws_connect(upstream, **connect_options)
        except Exception:  # also a bad URL or option: the client's writer thread must not outlive this call
            client.close(1011, "upstream unavailable")
            return 1011, "upstream unavailable"
    first: list[tuple[int, str]] = []

    def pump(source: WebSocket, sink: WebSocket) -> None:
        lost = source  # the side that a WsClosed is about
        try:
            while True:
                try:
                    message = source.recv(keepalive_s)
                except TimeoutError:
                    if source is client:
                        if time.monotonic() - client.last_rx > idle_timeout_s:
                            raise WsClosed(1001, "client is gone") from None
                        client.ping()
                    sink.ping()
                else:
                    lost = sink
                    sink.send(message)
                    lost = source
        except WsClosed as exc:
            first.append((exc.code, exc.reason))
            code = {1005: None, 1006: 1001 if lost is client else 1011}.get(exc.code, exc.code)
            for side in (sink, source):
                side.close(code, exc.reason)

    back = threading.Thread(target=pump, args=(upstream, client), name="ws-proxy", daemon=True)
    back.start()
    pump(client, upstream)
    back.join()
    return first[0]
