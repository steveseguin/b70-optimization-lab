"""Multi-model residency for the Arcane server: studio config, budgets, priority lanes, CORS/PNA and pairing auth.

Pure standard library and no GPU access. ModelRegistry never launches an engine itself: the caller injects
spawn_fn(spec), plus optional memory probes and a clock, so every policy here can be tested on a CPU.

Lock order: a held PriorityLaneGate slot, then ModelRegistry._load_lock, then ModelRegistry._lock. A gate's own
condition is never taken while _lock is held. Engines are spawned and closed outside _lock so that health checks and
requests for other models never wait on a model load.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
import errno
import hmac
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterator

if __package__:
    host_ram = importlib.import_module(".host_ram", __package__)
else:
    _hr_spec = importlib.util.spec_from_file_location(
        "_arcane_serve_host_ram", Path(__file__).with_name("host_ram.py"))
    if _hr_spec is None or _hr_spec.loader is None:
        raise ImportError("cannot load sibling host_ram.py")
    host_ram = importlib.util.module_from_spec(_hr_spec)
    sys.modules[_hr_spec.name] = host_ram
    _hr_spec.loader.exec_module(host_ram)
probe_host_ram_integrity = host_ram.probe_host_ram_integrity
read_swap_usage_mib = host_ram.read_swap_usage_mib

MODEL_KINDS = ("llm", "stt", "tts")
LANES = ("interactive", "translation", "background")
# How long to wait for a closed engine's memory to show up in the probes before evicting another model.
_RELEASE_WAIT_S = 0.5
# Shutdown waits this long for running requests, and for an engine another thread is already closing.
_CLOSE_DRAIN_S = 1.0
_CLOSE_JOIN_S = 10.0
_CANCEL_POLL_S = 0.1
_RETIRED = "its engine stopped; restart the server to load it again"
_BASE_ALLOW_HEADERS = ("Content-Type", "Authorization", "X-Arcane-Session", "X-Arcane-Priority",
                       "X-Arcane-Pair-Token")
_BASE_EXPOSE_HEADERS = ("X-Arcane-Model", "X-Arcane-Lane", "Retry-After")
# IDs are echoed in response headers, so they must stay plain printable ASCII.
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+@-]{0,127}")


class StudioConfigError(ValueError):
    """The studio config is invalid or unsafe."""


class ModelNotFoundError(LookupError):
    """No model or role has the requested name."""


class BudgetExceededError(RuntimeError):
    """A model does not fit in VRAM or host RAM, even after evicting every idle unpinned model."""

    def __init__(self, message: str = "", reason: str = "insufficient_vram", retry_after_s: int = 2) -> None:
        super().__init__(message or reason)
        self.reason = reason
        self.retry_after_s = retry_after_s


class ModelUnavailableError(RuntimeError):
    """The model's engine failed. Requests never restart it."""


class SpawnCleanupError(RuntimeError):
    """spawn_fn failed and could not close the pool it had started. That engine may still be alive.

    ModelRegistry keeps the pool and its VRAM on the books. Any spawn_fn exception with a pool attribute works too.
    """

    def __init__(self, message: str, pool: Any = None, measured_vram_mib: int = 0) -> None:
        super().__init__(message)
        self.pool = pool
        self.measured_vram_mib = measured_vram_mib


class PriorityQueueTimeoutError(TimeoutError):
    """A request waited too long for a slot."""


class RequestCancelledError(PriorityQueueTimeoutError):
    """The client gave up while its request was still waiting."""


def read_mem_available_mib(meminfo_path: str = "/proc/meminfo") -> int:
    """MemAvailable in MiB. MemFree is not a fallback: with a warm page cache it can read 1-3 GiB on a host with
    100+ GiB reclaimable (playbook/hardware/intel-bmg-g31.md, kcompactd0 incident)."""
    try:
        with open(meminfo_path, "r", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError(f"Cannot read MemAvailable from {meminfo_path}: {exc}") from exc
    raise RuntimeError(f"MemAvailable is missing from {meminfo_path}")


_XPU_CARD_RE = re.compile(r"^(?:[0-9]+|[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])$")


def read_xpu_smi_vram_free_mib(card: str) -> int | None:
    """Free VRAM in MiB on an Intel XPU card via xpu-smi, or None when unavailable or invalid."""
    exe = shutil.which("xpu-smi")
    if not exe:
        return None
    card = str(card).strip()
    if not _XPU_CARD_RE.fullmatch(card):
        return None
    try:
        proc = subprocess.run([exe, "discovery", "-d", card, "-j"],
                              stdin=subprocess.DEVNULL, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=3.0, check=False)
    except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("memory_free_size_byte")
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str) and raw.isascii() and raw.isdigit():
        try:
            val = int(raw)
        except ValueError:
            return None
    else:
        return None
    if val < 0:
        return None
    return val // (1024 * 1024)


def default_vram_free_mib_fn() -> Callable[[str], int | None] | None:
    """Live xpu-smi VRAM probe on non-Windows hosts that ship xpu-smi, else None."""
    if os.name != "nt" and shutil.which("xpu-smi"):
        return read_xpu_smi_vram_free_mib
    return None


@dataclass
class ModelSpec:
    id: str
    roles: tuple[str, ...] = ()
    kind: str = "llm"
    model_path: str = ""
    vision_path: str = ""
    card: str = "0"
    ctx: int = 8192
    kv: str = "f16"
    mode: str = "balanced"
    slots: int = 1
    env: dict[str, str] = field(default_factory=dict)
    vram_est_mib: int = 0
    host_ram_est_mib: int = 0
    pin: bool = False
    idle_ttl_s: float = 0.0
    default_lane: str = "interactive"
    max_concurrent: int = 0  # 0 means slots
    reserve_slots_for_higher: int = 0  # 0 means the lane policy's background reserve
    host_kv_cache_mib: int = 0
    prewarm_ram_mib: int = 0

    def effective_host_ram_mib(self) -> int:
        return max(self.host_ram_est_mib, self.prewarm_ram_mib + self.host_kv_cache_mib)


@dataclass
class ModelEntry:
    spec: ModelSpec
    pool: Any = None
    tok: Any = None
    chat_template: Any = None
    active_dialect: str = ""
    active_framing: str = ""
    state: str = "cold"  # cold | loading | ready | draining | error | parked
    last_used_s: float = 0.0
    in_flight: int = 0
    measured_vram_mib: int = 0
    parked_bytes: int = 0
    error: str = ""
    tag_details: dict[str, Any] = field(default_factory=dict)
    native_ctx_len: int = 0
    tag_size: int = 0
    tag_digest: str = ""
    closing: Any = field(default=None, repr=False)  # A pool being closed. Its memory still counts.


@dataclass
class BudgetConfig:
    card_total_mib: int = 32656
    vram_reserve_mib: int = 1024
    mem_available_floor_mib: int = 8192
    max_concurrent_loads: int = 1
    second_process_margin_mib: int = 512
    warm_ram_budget_mib: int = 0
    max_swap_growth_mib: int = 0
    ram_integrity_strict: bool = False


@dataclass
class LanePolicy:
    ranks: dict[str, int] = field(
        default_factory=lambda: {"interactive": 0, "translation": 1, "background": 2})
    aging_s: dict[str, float] = field(
        default_factory=lambda: {"interactive": 0.0, "translation": 10.0, "background": 30.0})
    reserve_slots: dict[str, int] = field(default_factory=lambda: {"background": 2})


@dataclass
class CorsConfig:
    origins: tuple[str, ...] = ()
    allow_private_network: bool = False

    def validate(self) -> None:
        if "*" in self.origins and set(self.origins) != {"*"}:
            raise StudioConfigError("CORS origins must be either \"*\" or a list of exact origins, not both")
        if self.allow_private_network and "*" in self.origins:
            raise StudioConfigError(
                "allow_private_network needs an explicit list of origins; with \"*\" any website could reach this server")

    def headers_for(self, origin: str | None, request_pna: bool = False,
                    is_preflight: bool = False) -> dict[str, str]:
        """CORS headers for one request. Origins match exactly; a foreign or missing origin gets none.

        Private-network access is granted only to a request that asked for it, which browsers do on preflight, and
        never through "*".
        """
        wildcard = "*" in self.origins
        if not origin or not (wildcard or origin in self.origins):
            return {}
        headers = {
            "Access-Control-Allow-Origin": "*" if wildcard else origin,
            "Access-Control-Allow-Headers": ", ".join(_BASE_ALLOW_HEADERS),
            "Access-Control-Expose-Headers": ", ".join(_BASE_EXPOSE_HEADERS),
        }
        if not wildcard:
            headers["Vary"] = "Origin"
        if is_preflight:
            headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        if self.allow_private_network and request_pna and not wildcard:
            headers["Access-Control-Allow-Private-Network"] = "true"
        return headers


@dataclass
class AuthConfig:
    token_env: str = "ARCANE_STUDIO_TOKEN"
    token_file: str = ""
    exempt_paths: tuple[str, ...] = ("/health", "/api/version")
    token: str = field(default="", repr=False)  # Keep it out of logs and tracebacks.


@dataclass
class StudioConfig:
    version: int = 1
    host: str = "127.0.0.1"
    port: int = 8001
    auth: AuthConfig = field(default_factory=AuthConfig)
    cors: CorsConfig = field(default_factory=CorsConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    lanes: LanePolicy = field(default_factory=LanePolicy)
    models: tuple[ModelSpec, ...] = ()


def _read_token_file(path: Path) -> str:
    """The token in an existing file, or "" if the file is missing or empty. Tightens a file others can access."""
    symlink = f"pairing token file {path} must not be a symbolic link"
    if path.is_symlink():  # O_NOFOLLOW is missing on Windows, and this names the problem.
        raise StudioConfigError(symlink)
    # O_NONBLOCK keeps a FIFO from hanging startup before the regular-file check.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return ""
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise StudioConfigError(symlink) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise StudioConfigError(f"pairing token file {path} must be a regular file")
        if os.name == "posix" and st.st_mode & 0o077:
            try:
                os.fchmod(fd, 0o600)
            except OSError as exc:
                raise StudioConfigError(f"pairing token file {path} is accessible to other users and cannot be made "
                                        f"private: {exc}") from exc
            print(f"[residency] WARNING pairing token file {path} was accessible to other users; its mode is now 0600. "
                  "Delete the file and restart to issue a new token", file=sys.stderr, flush=True)
        with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as fh:
            return fh.read().strip()
    finally:
        os.close(fd)


def load_or_create_token(auth: AuthConfig) -> str:
    """The pairing token: explicit, environment, file, else generated into token_file (0600).

    Returns "" (auth disabled) when none of these is configured.
    """
    if auth.token:
        return auth.token
    from_env = os.environ.get(auth.token_env, "").strip() if auth.token_env else ""
    if from_env:
        return from_env
    if not auth.token_file:
        return ""
    path = Path(auth.token_file).expanduser()
    token = _read_token_file(path)
    if token:
        return token
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Write beside the target and rename, so a reader never sees a partial token or a wider mode.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise
    return token


def _header(headers: Mapping[str, str], name: str) -> str:
    value = headers.get(name)
    if value is None:
        value = next((v for k, v in headers.items() if k.lower() == name.lower()), "")
    return str(value)


def verify_request(path: str, method: str, headers: Mapping[str, str], token: str,
                   exempt_paths: tuple[str, ...] = ("/health", "/api/version")) -> bool:
    method = method.upper()
    if not token or method == "OPTIONS" or (method in ("GET", "HEAD") and path.split("?", 1)[0] in exempt_paths):
        return True
    want = token.encode("utf-8")
    scheme, _, bearer = _header(headers, "Authorization").strip().partition(" ")
    offered = [_header(headers, "X-Arcane-Pair-Token").strip()]
    if scheme.lower() == "bearer":
        offered.append(bearer.strip())
    # surrogateescape: http.server headers may carry bytes that are not valid UTF-8.
    matches = [hmac.compare_digest(value.encode("utf-8", "surrogateescape"), want) for value in offered]
    return any(matches)


def _table(value: Any, where: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise StudioConfigError(f"{where} must be a JSON object")
    return value


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise StudioConfigError(f"{where} must be a list of nonempty strings")
    return tuple(v.strip() for v in value)


def _number(value: Any, where: str, *, minimum: int = 0, integer: bool = True) -> Any:
    ok = type(value) is int or (not integer and type(value) is float and math.isfinite(value))
    if not ok or value < minimum:
        raise StudioConfigError(f"{where} must be {'an integer' if integer else 'a number'} >= {minimum}")
    return value if integer else float(value)


def _boolean(value: Any, where: str) -> bool:
    if type(value) is not bool:
        raise StudioConfigError(f"{where} must be true or false")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise StudioConfigError(f"{where} must be a string")
    return value


def _canonical_cards(value: Any, where: str) -> list[str]:
    """Distinct card indexes without leading zeros, so "0" and "00" always mean the same card."""
    cards = []
    for part in str(value).split(","):
        part = part.strip()
        try:
            if not (part.isascii() and part.isdigit()):
                raise ValueError(part)
            cards.append(str(int(part)))
        except ValueError as exc:
            raise StudioConfigError(
                f"{where} must be a card index or a comma-separated list of distinct cards") from exc
    if len(set(cards)) != len(cards):
        raise StudioConfigError(f"{where} must not name the same card twice")
    return cards


def _warn_unknown(table: dict[str, Any], known: Any, where: str) -> None:
    unknown = sorted(set(table) - set(known))
    if unknown:
        print(f"[residency] WARNING ignoring unknown {where} settings: {', '.join(unknown)}",
              file=sys.stderr, flush=True)


def _parse_lanes(raw: dict[str, Any]) -> LanePolicy:
    policy = LanePolicy()
    for lane, value in raw.items():
        if lane not in LANES:
            raise StudioConfigError(f"lanes.{lane}: unknown lane; use {', '.join(LANES)}")
        opts = _table(value, f"lanes.{lane}")
        _warn_unknown(opts, ("rank", "aging_s", "reserve_slots"), f"lanes.{lane}")
        if "rank" in opts:
            policy.ranks[lane] = _number(opts["rank"], f"lanes.{lane}.rank")
        if "aging_s" in opts:
            policy.aging_s[lane] = _number(opts["aging_s"], f"lanes.{lane}.aging_s", integer=False)
        if "reserve_slots" in opts:
            policy.reserve_slots[lane] = _number(opts["reserve_slots"], f"lanes.{lane}.reserve_slots")
    return policy


def _parse_model(raw: Any, index: int, lanes: LanePolicy) -> ModelSpec:
    where = f"models[{index}]"
    raw = _table(raw, where)
    known = {f.name for f in fields(ModelSpec)}
    _warn_unknown(raw, known, where)
    name = raw.get("id")
    if not isinstance(name, str) or not _MODEL_NAME.fullmatch(name):
        raise StudioConfigError(f"{where}.id must be 1-128 letters, digits or ._:/+@- characters")
    where = f"model {name!r}"
    values: dict[str, Any] = {"id": name}
    for key in known & set(raw) - {"id"}:
        value, label = raw[key], f"{where}: {key}"
        if key == "roles":
            value = _strings(value, label)
            if any(not _MODEL_NAME.fullmatch(role) for role in value):
                raise StudioConfigError(f"{label} may only use letters, digits and ._:/+@- characters")
        elif key == "env":
            env = _table(value, label)
            if any(type(v) not in (str, int, float) for v in env.values()):
                raise StudioConfigError(f"{label} values must be strings or numbers")
            value = {k: str(v) for k, v in env.items()}
        elif key == "pin":
            value = _boolean(value, label)
        elif key == "idle_ttl_s":
            value = _number(value, label, integer=False)
        elif key in ("ctx", "slots"):
            value = _number(value, label, minimum=1)
        elif key in ("vram_est_mib", "host_ram_est_mib", "max_concurrent", "reserve_slots_for_higher",
                     "host_kv_cache_mib", "prewarm_ram_mib"):
            value = _number(value, label)
        elif key == "card":
            value = ",".join(_canonical_cards(value if type(value) is int else _text(value, label), label))
        else:
            value = _text(value, label)
        values[key] = value
    spec = ModelSpec(**values)
    if spec.model_path:
        spec.model_path = os.path.expanduser(spec.model_path)
    if spec.vision_path:
        spec.vision_path = os.path.expanduser(spec.vision_path)
    if spec.kind not in MODEL_KINDS:
        raise StudioConfigError(f"{where}: kind must be one of {', '.join(MODEL_KINDS)}")
    if spec.kind == "llm":
        for key in ("vram_est_mib", "host_ram_est_mib"):
            if getattr(spec, key) <= 0:
                raise StudioConfigError(f"{where}: {key} must be greater than 0 for an llm model")
    if spec.default_lane not in lanes.ranks:
        raise StudioConfigError(f"{where}: default_lane must be one of {', '.join(lanes.ranks)}")
    return spec


def load_studio_config(path: str | Path) -> StudioConfig:
    """Parse and validate a version 1 studio config. Reads no token and touches no model file."""
    try:
        raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise StudioConfigError(f"Cannot read studio config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StudioConfigError("The studio config must be a JSON object")
    if type(raw.get("version")) is not int or raw["version"] != 1:
        raise StudioConfigError(f"Unsupported studio config version {raw.get('version')!r}; expected 1")
    _warn_unknown(raw, {f.name for f in fields(StudioConfig)} | {"voice_server"}, "top-level")

    auth_raw = _table(raw.get("auth"), "auth")
    if "token" in auth_raw:
        raise StudioConfigError("Do not store auth.token in the config; use auth.token_file or auth.token_env")
    _warn_unknown(auth_raw, ("token_env", "token_file", "exempt_paths"), "auth")
    auth = AuthConfig()
    if "token_env" in auth_raw:
        auth.token_env = _text(auth_raw["token_env"], "auth.token_env")
    if "token_file" in auth_raw:
        auth.token_file = os.path.expanduser(_text(auth_raw["token_file"], "auth.token_file"))
    if "exempt_paths" in auth_raw:
        auth.exempt_paths = _strings(auth_raw["exempt_paths"], "auth.exempt_paths")

    cors_raw = _table(raw.get("cors"), "cors")
    _warn_unknown(cors_raw, {f.name for f in fields(CorsConfig)}, "cors")
    cors = CorsConfig(origins=_strings(cors_raw.get("origins", []), "cors.origins"),
                      allow_private_network=_boolean(cors_raw.get("allow_private_network", False),
                                                     "cors.allow_private_network"))
    cors.validate()

    budget_raw = _table(raw.get("budget"), "budget")
    known = {f.name for f in fields(BudgetConfig)}
    _warn_unknown(budget_raw, known, "budget")
    budget = BudgetConfig(**{
        k: (_boolean(v, f"budget.{k}") if k == "ram_integrity_strict" else _number(v, f"budget.{k}"))
        for k, v in budget_raw.items() if k in known
    })
    if budget.max_concurrent_loads != 1:
        raise StudioConfigError("budget.max_concurrent_loads must be 1: models load one at a time")

    lanes = _parse_lanes(_table(raw.get("lanes"), "lanes"))
    models_raw = raw.get("models")
    if not isinstance(models_raw, list) or not models_raw:
        raise StudioConfigError("models must be a nonempty list")
    models = tuple(_parse_model(m, i, lanes) for i, m in enumerate(models_raw))
    _name_index(models)
    port = _number(raw.get("port", 8001), "port")
    if port > 65535:
        raise StudioConfigError("port must be 0..65535")
    return StudioConfig(version=1, host=_text(raw.get("host", "127.0.0.1"), "host"), port=port,
                        auth=auth, cors=cors, budget=budget, lanes=lanes, models=models)


def _normalize(name: str) -> str:
    return name.strip().lower().removesuffix(":latest")


def _name_index(models: tuple[ModelSpec, ...]) -> dict[str, str]:
    """Every normalized ID and role mapped to its model ID. A shared name would make routing ambiguous."""
    index: dict[str, str] = {}
    for spec in models:
        for name in (spec.id, *spec.roles):
            key = _normalize(name)
            if key in index:
                raise StudioConfigError(f"Duplicate model ID or role {name!r} (models {index[key]!r} and {spec.id!r})")
            index[key] = spec.id
    return index


class _Waiter:
    __slots__ = ("lane", "rank", "aging_s", "since", "seq", "max_concurrent", "lane_cap")


class PriorityLaneGate:
    """One model's slots, handed to the most urgent waiter first.

    A waiter older than its lane's aging_s gets top rank. It then goes ahead of every newer request, so a steady
    stream of urgent work cannot starve it.
    """

    def __init__(self, policy: LanePolicy | None = None, clock_fn: Callable[[], float] = time.monotonic) -> None:
        self.policy = policy or LanePolicy()
        self._clock = clock_fn
        self._cond = threading.Condition()
        self._holders: dict[int, str] = {}  # reservation handle -> lane, oldest first
        self._waiting: list[_Waiter] = []
        self._seq = 0
        self._closed = False

    @property
    def in_flight(self) -> int:
        with self._cond:
            return len(self._holders)

    @property
    def waiting(self) -> int:
        with self._cond:
            return len(self._waiting)

    def _next(self) -> _Waiter | None:
        """The best waiter that fits now. A waiter in a capped lane never blocks the others."""
        now = self._clock()
        top = min(self.policy.ranks.values())

        def order(w: _Waiter) -> tuple[int, int]:
            aged = w.aging_s > 0 and now - w.since >= w.aging_s
            return (top if aged else w.rank), w.seq

        def fits(w: _Waiter) -> bool:
            return (len(self._holders) < w.max_concurrent
                    and sum(lane == w.lane for lane in self._holders.values()) < w.lane_cap)

        return min(filter(fits, self._waiting), key=order, default=None)

    def acquire(self, lane: str, max_concurrent: int, reserve_for_higher: int = 0,
                timeout_s: float = 300.0, cancel_event: threading.Event | None = None) -> int:
        """Wait for a slot and return its handle for release(). Setting cancel_event abandons the wait."""
        if lane not in self.policy.ranks:
            raise ValueError(f"Unknown priority lane {lane!r}; use {', '.join(self.policy.ranks)}")
        w = _Waiter()
        w.lane, w.rank, w.aging_s = lane, self.policy.ranks[lane], self.policy.aging_s.get(lane, 0.0)
        w.max_concurrent = w.lane_cap = max(1, max_concurrent)
        # Nothing outranks the top lane, so it gives up slots only if the policy says so by name.
        reserves = lane in self.policy.reserve_slots or w.rank > min(self.policy.ranks.values())
        if reserves and w.max_concurrent >= 4 and reserve_for_higher > 0:
            w.lane_cap = max(1, w.max_concurrent - reserve_for_higher)
        # An injected clock advances without waking anyone, so poll it. Waking once a second otherwise also catches a
        # waiter whose aging changed the order after the last notification.
        polled = cancel_event is not None or self._clock is not time.monotonic
        poll_s = _CANCEL_POLL_S if polled else 1.0
        # A stopped injected clock must not turn a bounded wait into an endless one.
        real_deadline = time.monotonic() + timeout_s
        with self._cond:
            w.since = self._clock()
            deadline = w.since + timeout_s
            self._seq += 1
            w.seq = self._seq
            self._waiting.append(w)
            waited = False
            try:
                while True:
                    if self._closed:
                        raise ModelUnavailableError("The server is shutting down")
                    if cancel_event is not None and cancel_event.is_set():
                        raise RequestCancelledError(f"The request was cancelled while waiting for a {lane} slot")
                    left = min(deadline - self._clock(), real_deadline - time.monotonic())
                    # An expired waiter must not take a slot. One that never waited may still use a free one.
                    if waited and left <= 0:
                        raise PriorityQueueTimeoutError(f"No {lane} slot became free within {timeout_s:g} s")
                    if self._next() is w:
                        self._holders[w.seq] = lane
                        return w.seq
                    if left > 0:
                        self._cond.wait(min(left, poll_s))
                    waited = True
            finally:
                self._waiting.remove(w)
                # Another slot may still be free for the next waiter.
                self._cond.notify_all()

    def release(self, handle: int | None = None) -> bool:
        """Free the slot behind this handle, once. Without a handle, free the oldest slot. False if none was held."""
        with self._cond:
            if handle is None:
                handle = next(iter(self._holders), None)
            if self._holders.pop(handle, None) is None:
                return False
            self._cond.notify_all()
            return True

    def close(self) -> None:
        """Fail current and future waiters. Holders finish normally."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()


def _cards(spec: ModelSpec) -> list[str]:
    return _canonical_cards(spec.card, f"model {spec.id!r}: card") if str(spec.card).strip() else ["0"]


class Lease(tuple):
    """(entry, replica) from ModelRegistry.acquire(). Pass its handle to release() to free exactly this lane slot."""

    handle: int

    def __new__(cls, entry: ModelEntry, replica: Any, handle: int) -> Lease:
        lease = super().__new__(cls, (entry, replica))
        lease.handle = handle
        return lease


class ModelRegistry:
    """Models by ID and role, loaded on demand within the VRAM and host-RAM budget."""

    _LOADED_FIELDS = ("pool", "tok", "chat_template", "active_dialect", "active_framing",
                      "measured_vram_mib", "tag_details", "tag_size", "tag_digest", "native_ctx_len")

    def __init__(self, config: StudioConfig, spawn_fn: Callable[[ModelSpec], Any], *,
                 mem_available_mib_fn: Callable[[], int] = read_mem_available_mib,
                 vram_free_mib_fn: Callable[[str], int | None] | None = None,
                 clock_fn: Callable[[], float] = time.monotonic,
                 swap_used_mib_fn: Callable[[], int] | None = None,
                 ram_integrity_fn: Callable[[], Any] | None = None) -> None:
        if not config.models:
            raise StudioConfigError("models must not be empty")
        self.config = config
        self._spawn = spawn_fn
        self._mem_available = mem_available_mib_fn
        self._vram_free = vram_free_mib_fn
        self._clock = clock_fn
        self._swap_used = swap_used_mib_fn or read_swap_usage_mib
        self._ram_integrity_fn = ram_integrity_fn or probe_host_ram_integrity
        self._baseline_swap_mib: int | None = self._safe_swap_used_mib()
        self._integrity_cache: tuple[float, Any] | None = None
        self._integrity_cache_ttl_s = 30.0
        self._names = _name_index(config.models)
        for spec in config.models:
            _cards(spec)  # A bad card must fail here, not in the middle of a request.
        self.entries: dict[str, ModelEntry] = {spec.id: ModelEntry(spec) for spec in config.models}
        self._gates = {spec.id: PriorityLaneGate(config.lanes, clock_fn) for spec in config.models}
        self._lock = threading.RLock()  # entry state and in_flight
        self._changed = threading.Condition(self._lock)  # a request finished or an engine closed
        self._load_lock = threading.Lock()  # one load or idle reap at a time
        self._leases: dict[str, set[int]] = {spec.id: set() for spec in config.models}  # unreleased handles
        self._closing = False

    # Routing -------------------------------------------------------------------------------------------------

    def _default(self) -> ModelEntry:
        entries = list(self.entries.values())
        return next((e for e in entries if e.spec.kind == "llm"), entries[0])

    def resolve(self, name: str | None) -> ModelEntry:
        if name is None or (isinstance(name, str) and not name.strip()):
            return self._default()
        model_id = self._names.get(_normalize(name)) if isinstance(name, str) else None
        if model_id is None:
            raise ModelNotFoundError(f"model {name!r} not found")
        return self.entries[model_id]

    # Budget --------------------------------------------------------------------------------------------------

    @staticmethod
    def _vram_mib(entry: ModelEntry) -> int:
        return entry.measured_vram_mib or entry.spec.vram_est_mib

    @staticmethod
    def _resident(entry: ModelEntry) -> bool:
        # Parked models keep their pool process alive in anonymous host RAM but hold zero VRAM.
        return entry.state != "parked" and (entry.pool is not None or entry.closing is not None)

    def _parked_ram_mib(self) -> int:
        with self._lock:
            total_bytes = sum(
                (e.parked_bytes or e.spec.effective_host_ram_mib() * 1024 * 1024)
                for e in self.entries.values() if e.state == "parked"
            )
        return math.ceil(total_bytes / (1024 * 1024))

    def _residents(self, card: str, exclude: ModelEntry) -> list[ModelEntry]:
        with self._lock:
            return [e for e in self.entries.values()
                    if e is not exclude and self._resident(e) and card in _cards(e.spec)]

    def _card_share(self, entry: ModelEntry) -> int:
        return math.ceil(self._vram_mib(entry) / len(_cards(entry.spec)))

    def _safe_swap_used_mib(self) -> int | None:
        try:
            value = self._swap_used()
        except (RuntimeError, OSError, ValueError, TypeError):
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value

    def _swap_growth_with_baseline(self, used: int | None) -> tuple[int, int | None]:
        with self._lock:
            if used is not None and self._baseline_swap_mib is None:
                self._baseline_swap_mib = used
            baseline = self._baseline_swap_mib
        if used is None or baseline is None:
            return 0, baseline
        return max(0, used - baseline), baseline

    def _swap_growth_mib(self, used: int | None = None) -> int:
        if used is None:
            used = self._safe_swap_used_mib()
        growth, _ = self._swap_growth_with_baseline(used)
        return growth

    def _cached_ram_integrity(self) -> Any:
        now = self._clock()
        with self._lock:
            cached = self._integrity_cache
            if cached is not None and 0.0 <= now - cached[0] < self._integrity_cache_ttl_s:
                return cached[1]
        report = self._ram_integrity_fn()
        with self._lock:
            cur = self._integrity_cache
            if cur is None or now >= cur[0]:
                self._integrity_cache = (now, report)
        return report

    def _check_ram_integrity_strict(self, spec: ModelSpec) -> None:
        if not self.config.budget.ram_integrity_strict:
            return
        report = self._ram_integrity_fn()  # Bypass the health cache for admission decisions.
        self._integrity_cache = (self._clock(), report)
        if not report.available:
            detail = report.error or "host RAM integrity probe unavailable"
            print(f"[residency] WARNING host RAM integrity ({spec.id}): {detail}", file=sys.stderr, flush=True)
            raise BudgetExceededError(
                f"{spec.id} refused on host RAM integrity: {detail}",
                "host_ram_integrity",
            )
        if report.offline_blocks and not report.cmdline_has_badram_persistence:
            raise BudgetExceededError(
                f"{spec.id} refused on host RAM integrity: offline memory blocks {list(report.offline_blocks)} "
                "lack persistent memmap=/badram= kernel cmdline fencing",
                "host_ram_integrity",
            )
        for warning in report.warnings:
            print(f"[residency] WARNING host RAM integrity ({spec.id}): {warning}", file=sys.stderr, flush=True)
        if report.error:
            print(f"[residency] WARNING host RAM integrity ({spec.id}): {report.error}", file=sys.stderr, flush=True)

    def _other_parked_ram_mib(self, entry: ModelEntry | None) -> int:
        with self._lock:
            total_bytes = sum(
                (e.parked_bytes or e.spec.effective_host_ram_mib() * 1024 * 1024)
                for e in self.entries.values() if e.state == "parked" and e is not entry
            )
        return math.ceil(total_bytes / (1024 * 1024))

    def _read_vram_free(self, card: str) -> int | None:
        if self._vram_free is None:
            return None
        raw = self._vram_free(card)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            return raw
        return None

    def _shortfall_detail(self, entry: ModelEntry, *,
                          require_measured_cards: set[str] | None = None
                          ) -> tuple[str, str, str, bool] | None:
        """(reason, card, message, measured) for the first budget shortfall, or None when it fits."""
        spec, budget = entry.spec, self.config.budget
        swap_growth = self._swap_growth_mib()
        if swap_growth > budget.max_swap_growth_mib:
            return ("swap_growth_exceeded", "",
                    f"{spec.id} blocked by swap growth: {swap_growth} MiB used above the "
                    f"{self._baseline_swap_mib} MiB baseline exceeds the {budget.max_swap_growth_mib} MiB limit",
                    False)
        # Check host RAM headroom before VRAM so a host-RAM-short load unloads (never parks) victims.
        # A parked model's own slabs already sit in anonymous RAM (already deducted from MemAvailable)
        # and unparking releases its warm-budget share rather than claiming more, so only the floor applies.
        is_parked = entry.state == "parked"
        available = self._mem_available()
        host_need = 0 if is_parked else spec.effective_host_ram_mib()
        parked_ram_mib = self._other_parked_ram_mib(entry)
        warm_headroom_mib = 0 if is_parked else max(0, budget.warm_ram_budget_mib - parked_ram_mib)
        floor_with_warm = budget.mem_available_floor_mib + warm_headroom_mib
        if available - host_need < floor_with_warm:
            return ("insufficient_host_ram", "",
                    f"{spec.id} needs {host_need} MiB of host RAM above the {budget.mem_available_floor_mib} MiB "
                    f"floor plus {warm_headroom_mib} MiB remaining warm budget ({parked_ram_mib} MiB already parked "
                    f"of {budget.warm_ram_budget_mib} MiB); {available} MiB is available", False)
        cards = _cards(spec)
        need = math.ceil(spec.vram_est_mib / len(cards))
        for card in cards:
            residents = self._residents(card, entry)
            free = self._read_vram_free(card)
            measured = free is not None
            if not measured:
                if require_measured_cards and card in require_measured_cards:
                    return ("vram_probe_unavailable", card,
                            f"{spec.id} cannot verify free VRAM on card {card}: live probe unavailable", False)
                free = budget.card_total_mib - sum(map(self._card_share, residents))
            free -= budget.vram_reserve_mib + (budget.second_process_margin_mib if residents else 0)
            if need > free:
                return ("insufficient_vram", card,
                        f"{spec.id} needs {need} MiB of VRAM on card {card}; {max(0, free)} MiB is available",
                        measured)
        return None

    def _shortfall(self, entry: ModelEntry) -> tuple[str, str, str] | None:
        """(reason, card, message) for the first budget this model breaks, or None when it fits."""
        detail = self._shortfall_detail(entry)
        return None if detail is None else detail[:3]

    def _claim_victim(self, entry: ModelEntry, card: str,
                      *, measured: bool = False) -> ModelEntry | None:
        """Mark the least recently used idle, unpinned model as draining. An empty card means any card."""
        with self._lock:
            idle = [e for e in self.entries.values()
                    if e is not entry and e.pool is not None and e.state == "ready"
                    and e.in_flight == 0 and not e.spec.pin and (not card or card in _cards(e.spec))]
            if card and not measured:
                # Tracked VRAM is plain arithmetic. Keep idle models when closing all of them would not help.
                budget = self.config.budget
                kept = [e for e in self._residents(card, entry) if e not in idle]
                room = (budget.card_total_mib - budget.vram_reserve_mib - sum(map(self._card_share, kept))
                        - (budget.second_process_margin_mib if kept else 0))
                if math.ceil(entry.spec.vram_est_mib / len(_cards(entry.spec))) > room:
                    return None
            victim = min(idle, key=lambda e: e.last_used_s, default=None)
            if victim is not None:
                victim.state = "draining"
            return victim

    def _check_wanted(self, cancel_event: threading.Event | None) -> None:
        """Raise if this load is pointless now. Not under _lock: is_set() may poll the client's socket."""
        if self._closing:
            raise ModelUnavailableError("The server is shutting down")
        if cancel_event is not None and cancel_event.is_set():
            raise RequestCancelledError("request cancelled while waiting to load")

    def _claim_parked_victim(self, entry: ModelEntry) -> ModelEntry | None:
        """Oldest idle unpinned parked model, marked draining. Parked slabs free RAM, never VRAM."""
        with self._lock:
            idle = [e for e in self.entries.values()
                    if e is not entry and e.state == "parked" and e.pool is not None
                    and e.in_flight == 0 and not e.spec.pin]
            victim = min(idle, key=lambda e: e.last_used_s, default=None)
            if victim is not None:
                victim.state = "draining"
            return victim

    def _claim_parked_vram_victim(self, entry: ModelEntry, card: str) -> ModelEntry | None:
        """Oldest idle unpinned parked model on the constrained card, marked draining.

        Parked worker processes can still pin residual VRAM (e.g. BO cache) that only process exit frees.
        """
        with self._lock:
            idle = [e for e in self.entries.values()
                    if e is not entry and e.state == "parked" and e.pool is not None
                    and e.in_flight == 0 and not e.spec.pin
                    and (not card or card in _cards(e.spec))]
            victim = min(idle, key=lambda e: e.last_used_s, default=None)
            if victim is not None:
                victim.state = "draining"
            return victim

    def _maybe_park(self, victim: ModelEntry) -> None:
        """Park a claimed idle VRAM resident into warm host RAM when eligible, else leave it for _unload.

        Fail closed on any park() error: close the pool completely so neither a wedged worker nor leaked
        memory can remain beside the new load.
        """
        budget = self.config.budget
        pool = victim.pool
        if pool is None or budget.warm_ram_budget_mib <= 0:
            return
        supports = getattr(pool, "supports_park", None)
        if not callable(supports):
            return
        try:
            if not supports():
                return
        except Exception:
            return
        except BaseException:
            self._unload(victim)
            raise
        parked_ram_mib = self._parked_ram_mib()
        if parked_ram_mib + victim.spec.effective_host_ram_mib() > budget.warm_ram_budget_mib:
            return
        try:
            available = self._mem_available()
        except Exception:
            # Keep victim "draining" so concurrent acquire() cannot grab a lease before caller unloads it.
            return
        except BaseException:
            self._unload(victim)
            raise
        if (available < budget.mem_available_floor_mib
                or available < budget.mem_available_floor_mib + max(0, budget.warm_ram_budget_mib - parked_ram_mib)):
            # Host RAM is already short: caller unloads the victim fully instead of parking more into RAM.
            return
        if self._swap_growth_mib() > budget.max_swap_growth_mib:
            with self._lock:
                if victim.state == "draining" and victim.pool is not None:
                    victim.state = "ready"
            raise BudgetExceededError(
                f"{victim.spec.id} blocked by swap growth before parking: swap usage exceeds the "
                f"{budget.max_swap_growth_mib} MiB limit above baseline",
                "swap_growth_exceeded",
            )
        try:
            print(f"[residency] parking idle model {victim.spec.id}", file=sys.stderr, flush=True)
            result = pool.park()
            nbytes = int(result[0] if isinstance(result, (tuple, list)) else (result or 0))
        except Exception as exc:
            print(f"[residency] park failed for {victim.spec.id}: {exc}; closing pool cleanly",
                  file=sys.stderr, flush=True)
            with self._lock:
                victim.parked_bytes = 0
            self._unload(victim)
            return
        except BaseException:
            self._unload(victim)
            raise
        with self._lock:
            victim.parked_bytes = nbytes if nbytes > 0 else victim.spec.effective_host_ram_mib() * 1024 * 1024
            victim.error = ""
            victim.state = "parked"

    def _make_room(self, entry: ModelEntry, cancel_event: threading.Event | None = None) -> None:
        measured_reclaimed_cards: set[str] = set()
        while (short := self._shortfall_detail(
                entry, require_measured_cards=measured_reclaimed_cards)) is not None:
            reason, card, message, measured = short
            self._check_wanted(cancel_event)
            if reason == "swap_growth_exceeded":
                # Swap growth is a host-wide alarm; evicting healthy idle models cannot fix it.
                raise BudgetExceededError(message, reason)
            if reason == "vram_probe_unavailable":
                # Reclaim on this card already trusted a live probe; never fall back to estimates after it went dark.
                raise BudgetExceededError(message, "insufficient_vram")
            # A stopped engine frees its memory without costing a healthy model its place.
            if not self._drop_retired(entry):
                reclaim_parked = False
                victim = None
                if reason == "insufficient_vram" and measured:
                    # Real measured shortfall: reclaim residual parked VRAM on this card before evicting
                    # additional healthy ready models. A parked pool is closed, never re-parked.
                    victim = self._claim_parked_vram_victim(entry, card)
                    if victim is not None:
                        reclaim_parked = True
                if victim is None:
                    if reason == "insufficient_vram":
                        victim = self._claim_victim(entry, card, measured=measured)
                    else:
                        # Host RAM is short: reclaim anonymous slabs of parked models before killing live workers.
                        victim = self._claim_parked_victim(entry) or self._claim_victim(entry, "")
                if victim is None:
                    raise BudgetExceededError(message, reason)
                if reason == "insufficient_vram" and measured:
                    measured_reclaimed_cards.add(card)
                try:
                    if reason == "insufficient_vram" and not reclaim_parked:
                        self._maybe_park(victim)
                    with self._lock:
                        still_draining = victim.state == "draining"
                    if still_draining:
                        print(f"[residency] evicting idle model {victim.spec.id} to load {entry.spec.id}",
                              file=sys.stderr, flush=True)
                        self._unload(victim)
                except BudgetExceededError:
                    raise
                except Exception as exc:
                    # Its engine may still be alive and holding memory. Do not start another one beside it.
                    raise BudgetExceededError(f"{message}; {victim.spec.id} could not be unloaded", reason) from exc
            deadline = time.monotonic() + _RELEASE_WAIT_S
            while (measured or card in measured_reclaimed_cards or not card) and time.monotonic() < deadline:
                detail = self._shortfall_detail(entry, require_measured_cards=measured_reclaimed_cards)
                if detail is None:
                    return
                if detail[0] == "vram_probe_unavailable":
                    raise BudgetExceededError(detail[2], "insufficient_vram")
                if detail[0] == "insufficient_vram" and not detail[3]:
                    break
                time.sleep(0.05)

    # Loading and unloading -----------------------------------------------------------------------------------

    def _unload(self, entry: ModelEntry, state: str = "cold", *,
                pool_stopped_by_unpark: bool = False) -> None:
        """Close an entry nobody can acquire any more. A failed model stays "error" and is never made cold again.

        The entry keeps its pool, which counts against the budget, until close() returns. If close() fails, the engine
        may still be alive: the entry becomes "error" and the exception is raised, so nothing is started in its place.
        pool_stopped_by_unpark marks a pool whose live workers unpark() already closed after failing: their exit is
        cleanup, not spontaneous engine retirement, so the entry may still cold-load.
        """
        with self._lock:
            tok, pool = entry.tok, entry.pool
            if entry.closing is not None or (tok is None and pool is None):
                return  # Another thread is closing it, or it was never loaded.
            if entry.state != "error":
                if not pool_stopped_by_unpark and pool is not None and pool.all_retired():
                    entry.state, entry.error = "error", _RETIRED
                else:
                    entry.state = "draining"
            entry.tok = None
            entry.closing = pool
        failure: BaseException | None = None
        for part in (tok, pool):
            close = getattr(part, "close", None)
            if close is None:
                continue
            try:
                close()
            except BaseException as exc:
                print(f"[residency] {entry.spec.id} cleanup failed: {exc}", file=sys.stderr, flush=True)
                if part is pool or not isinstance(exc, Exception):
                    failure = exc
        with self._changed:
            entry.closing = None
            entry.parked_bytes = 0
            if failure is not None:
                entry.state, entry.error = "error", f"cleanup failed: {failure}"
            else:
                entry.pool = None
                entry.measured_vram_mib = 0
                if entry.state != "error":
                    entry.state = state
            self._changed.notify_all()
        if failure is not None:
            raise failure

    def _drop_retired(self, exclude: ModelEntry | None = None) -> list[str]:
        """Unload idle models whose engine already stopped, pinned or not. They stay "error" until a restart."""
        with self._lock:
            dead = [e for e in self.entries.values()
                    if e is not exclude and e.state in ("ready", "parked") and e.pool is not None and e.in_flight == 0
                    and e.pool.all_retired()]
            for entry in dead:
                entry.state, entry.error = "error", _RETIRED
        for entry in dead:
            print(f"[residency] {entry.spec.id}: {_RETIRED}", file=sys.stderr, flush=True)
            with suppress(Exception):  # Logged and recorded by _unload.
                self._unload(entry, "error")
        return [e.spec.id for e in dead]

    @contextmanager
    def _loading(self, cancel_event: threading.Event | None, deadline: float | None) -> Iterator[None]:
        """Hold _load_lock. A cancelled or expired request stops waiting for another model's load."""
        if cancel_event is None and deadline is None:
            self._load_lock.acquire()
        else:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RequestCancelledError("The request was cancelled while waiting for a model to load")
                left = _CANCEL_POLL_S if deadline is None else min(_CANCEL_POLL_S, deadline - time.monotonic())
                if self._load_lock.acquire(timeout=max(0.0, left)):
                    break
                if left <= 0:
                    raise PriorityQueueTimeoutError("Another model is still loading")
        try:
            yield
        finally:
            self._load_lock.release()

    def _ready(self, entry: ModelEntry, retry_failed: bool) -> bool:
        """True if the entry can serve now, False if it may be loaded. Raises if it must not be."""
        with self._lock:
            if self._closing:
                raise ModelUnavailableError("The server is shutting down")
            retired = entry.state in ("ready", "parked") and entry.pool is not None and entry.pool.all_retired()
            if retired:
                entry.state, entry.error = "error", _RETIRED
            if entry.state == "ready" and entry.pool is not None:
                entry.last_used_s = self._clock()
                return True
            if entry.state != "error" or (retry_failed and not self._resident(entry) and entry.error != _RETIRED):
                return False
            idle = entry.in_flight == 0
        if retired and idle:  # Otherwise its last request unloads it.
            print(f"[residency] {entry.spec.id}: {_RETIRED}", file=sys.stderr, flush=True)
            with suppress(Exception):  # Logged and recorded by _unload.
                self._unload(entry, "error")
        # entry.error can name local paths, and this message reaches HTTP clients.
        raise ModelUnavailableError(
            f"model {entry.spec.id!r} is unavailable after an engine failure; see the server log")

    def ensure_loaded(self, entry: ModelEntry, *, retry_failed: bool = True,
                      cancel_event: threading.Event | None = None, deadline: float | None = None) -> ModelEntry:
        """Load a model if needed, one at a time. retry_failed=False refuses a model that already failed to load.

        An engine that stopped after loading is never restarted, pinned or not, whatever retry_failed says.
        cancel_event and deadline (time.monotonic) bound the wait for other loads, not a load that has started.
        """
        if self._ready(entry, retry_failed):
            return entry
        with self._loading(cancel_event, deadline):
            self._check_wanted(cancel_event)
            if self._ready(entry, retry_failed):
                return entry
            spec = entry.spec
            if spec.kind == "llm" and (spec.vram_est_mib <= 0 or spec.host_ram_est_mib <= 0):
                raise BudgetExceededError(f"{spec.id} needs a positive vram_est_mib and host_ram_est_mib",
                                          "missing_budget_estimate")
            self._check_ram_integrity_strict(spec)
            self._make_room(entry, cancel_event)
            self._check_wanted(cancel_event)
            if entry.state == "parked" and entry.pool is not None:
                pool = entry.pool
                try:
                    pool.unpark()
                except Exception as exc:
                    was_retired = getattr(pool, "last_unpark_was_retired", None)
                    if was_retired is not None:
                        dead = bool(was_retired)
                    else:
                        try:
                            dead = bool(pool.all_retired())
                        except Exception:
                            dead = False
                    if dead:
                        print(f"[residency] {spec.id}: {_RETIRED}", file=sys.stderr, flush=True)
                        with self._lock:
                            entry.state, entry.error = "error", _RETIRED
                        with suppress(Exception):  # Logged and recorded by _unload.
                            self._unload(entry, "error")
                        raise ModelUnavailableError(
                            f"model {spec.id!r} is unavailable after an engine failure; see the server log") from exc
                    print(f"[residency] unpark failed for {spec.id}: {exc}; falling back to cold load",
                          file=sys.stderr, flush=True)
                    self._unload(entry, "cold", pool_stopped_by_unpark=(was_retired is False))
                    with self._lock:
                        unpark_failed_error = entry.state == "error"
                    if unpark_failed_error:
                        raise ModelUnavailableError(
                            f"model {spec.id!r} is unavailable after an engine failure; see the server log") from exc
                    self._check_wanted(cancel_event)
                    self._make_room(entry, cancel_event)
                    self._check_wanted(cancel_event)
                except BaseException:
                    with self._lock:
                        entry.parked_bytes = 0
                    self._unload(entry, "cold",
                                 pool_stopped_by_unpark=(getattr(pool, "last_unpark_was_retired", None) is False))
                    raise
                else:
                    with self._lock:
                        entry.parked_bytes = 0
                        entry.error = ""
                        entry.measured_vram_mib = entry.measured_vram_mib or spec.vram_est_mib
                        entry.last_used_s = self._clock()
                        entry.state = "ready"
                    return entry
            with self._lock:
                entry.state, entry.error = "loading", ""
            try:
                loaded = self._spawn(entry.spec)
                values = loaded if isinstance(loaded, Mapping) else {
                    k: getattr(loaded, k) for k in self._LOADED_FIELDS if hasattr(loaded, k)}
                if values.get("pool") is None:
                    raise RuntimeError("spawn_fn returned no pool")
            except BaseException as exc:
                pool = getattr(exc, "pool", None)
                with self._lock:
                    entry.state, entry.error = "error", str(exc) or type(exc).__name__
                    if pool is not None:
                        # Its engine may still be alive. While the entry holds it, the VRAM counts and nothing reloads.
                        entry.pool = pool
                        entry.measured_vram_mib = getattr(exc, "measured_vram_mib", 0) or spec.vram_est_mib
                raise
            with self._lock:
                for key in self._LOADED_FIELDS:
                    if values.get(key) is not None:
                        setattr(entry, key, values[key])
                entry.last_used_s = self._clock()
                entry.state = "ready"
            return entry

    def reap_idle(self) -> list[str]:
        """Close unpinned models that outlived idle_ttl_s and return their IDs. Skips a round while a model is loading.

        A model whose engine stopped by itself is unloaded too, but as "error": no later request may restart it.
        """
        if not self._load_lock.acquire(blocking=False):
            return []
        try:
            self._drop_retired()
            now = self._clock()
            with self._lock:
                idle = [e for e in self.entries.values()
                        if e.state in ("ready", "parked") and e.pool is not None and e.in_flight == 0 and not e.spec.pin
                        and e.spec.idle_ttl_s > 0 and now - e.last_used_s >= e.spec.idle_ttl_s]
                for entry in idle:
                    entry.state = "draining"
            reaped = []
            for entry in idle:
                with suppress(Exception):  # Logged and recorded by _unload. The other models still get their turn.
                    self._unload(entry)
                    reaped.append(entry.spec.id)
            return reaped
        finally:
            self._load_lock.release()

    # Requests ------------------------------------------------------------------------------------------------

    def acquire(self, requested_model: str | None = None, *, lane: str | None = None, timeout_s: float = 300.0,
                cancel_event: threading.Event | None = None) -> Lease:
        """Wait for a slot in the lane, load the model if it is cold and reserve a replica: (entry, replica).

        timeout_s covers waiting for the slot and for other loads. Setting cancel_event abandons either wait.
        """
        entry = self.resolve(requested_model)
        spec = entry.spec
        gate = self._gates[spec.id]
        lane = lane or spec.default_lane
        reserves = self.config.lanes.reserve_slots
        reserve = (spec.reserve_slots_for_higher or reserves[lane]) if lane in reserves else 0
        deadline = time.monotonic() + timeout_s
        handle = gate.acquire(lane, spec.max_concurrent or spec.slots, reserve, timeout_s, cancel_event)
        try:
            while True:
                self.ensure_loaded(entry, retry_failed=False, cancel_event=cancel_event, deadline=deadline)
                self._check_wanted(cancel_event)
                with self._lock:
                    # An eviction can slip in between the load and this reservation. Then load again.
                    if entry.state == "ready" and entry.pool is not None:
                        entry.in_flight += 1
                        pool = entry.pool
                        break
            try:
                lease = Lease(entry, pool.acquire(), handle)
            except BaseException:
                self._finish(entry)
                raise
            with self._lock:
                self._leases[spec.id].add(handle)
            return lease
        except BaseException:
            gate.release(handle)
            raise

    def _finish(self, entry: ModelEntry) -> None:
        with self._changed:
            entry.in_flight = max(0, entry.in_flight - 1)
            entry.last_used_s = self._clock()
            if entry.state == "ready" and entry.pool is not None and entry.pool.all_retired():
                # Never restart it here: a crashing engine must not be cycled by incoming requests.
                entry.state, entry.error = "error", _RETIRED
            dead = entry.state == "error" and entry.pool is not None and entry.in_flight == 0
            self._changed.notify_all()
        if dead:
            with suppress(Exception):  # Logged and recorded by _unload. This request itself is done.
                self._unload(entry, "error")

    def release(self, entry: ModelEntry, replica: Any, *, gen_tokens: int | None = None,
                handle: int | None = None) -> None:
        """Return a replica and its lane slot, once: a released or unknown handle does nothing.

        Without the Lease's handle, the model's oldest lease is released.
        """
        with self._lock:
            leases = self._leases[entry.spec.id]
            if handle is None:
                handle = min(leases, default=None)
            if handle not in leases:
                return
            leases.remove(handle)
            pool = entry.pool  # None if a shutdown had to close the engine under this request.
        try:
            if pool is None:
                pass
            elif gen_tokens is None:
                pool.release(replica)
            else:
                pool.release(replica, gen_tokens=gen_tokens)
        finally:
            try:
                self._finish(entry)
            finally:
                self._gates[entry.spec.id].release(handle)

    # Listings ------------------------------------------------------------------------------------------------

    def _named(self) -> list[tuple[str, ModelEntry]]:
        return [(name, e) for e in self.entries.values() for name in (e.spec.id, *e.spec.roles)]

    @staticmethod
    def _entry_has_vision(entry: ModelEntry) -> bool:
        if entry.spec.vision_path:
            return True
        pool = entry.pool
        if pool is None:
            return False
        primary = getattr(pool, "primary", None)
        eng = getattr(primary, "engine", None)
        if eng is None:
            return False
        caps = getattr(eng, "capabilities", None)
        if isinstance(caps, Mapping) and "vision" in caps:
            return caps["vision"] in (True, "1", 1)
        return bool(getattr(eng, "vision", ""))

    def models_list(self) -> list[dict[str, Any]]:
        created = int(time.time())
        out = []
        for name, e in self._named():
            has_vision = self._entry_has_vision(e)
            out.append({
                "id": name, "object": "model", "created": created, "owned_by": "arcane", "root": e.spec.id,
                "state": e.state, "roles": list(e.spec.roles), "kind": e.spec.kind, "vram_est_mib": e.spec.vram_est_mib,
                "vision": has_vision,
                "input_modalities": ["text", "image"] if has_vision else ["text"],
            })
        return out

    def tags_list(self) -> list[dict[str, Any]]:
        out = []
        for name, e in self._named():
            size, modified = e.tag_size, 0.0
            with suppress(OSError):
                st = os.stat(e.spec.model_path)
                size, modified = size or st.st_size, st.st_mtime
            out.append({
                "name": name, "model": name, "size": size, "digest": e.tag_digest,
                "modified_at": datetime.fromtimestamp(modified, timezone.utc).isoformat().replace("+00:00", "Z"),
                "details": dict(e.tag_details),
            })
        return out

    def health_summary(self) -> dict[str, Any]:
        """Aggregate state, with the primary model's replica fields where single-model clients expect them."""
        summary: dict[str, Any] = {"capabilities": {}, "replicas": 0, "ready_replicas": 0, "total_slots": 0,
                                   "continuous_batching": False, "replica_status": []}
        pool = self._primary_pool()
        if pool is not None:
            state = pool.health_summary()
            if isinstance(state, Mapping):
                summary.update(state)
        # A gate has its own lock. Read it before taking _lock, never inside.
        queued = {model_id: gate.waiting for model_id, gate in self._gates.items()}
        with self._lock:
            models = {e.spec.id: {
                "state": e.state, "kind": e.spec.kind, "roles": list(e.spec.roles), "in_flight": e.in_flight,
                "queued": queued[e.spec.id], "pinned": e.spec.pin, "card": e.spec.card,
                "vram_mib": self._vram_mib(e) if self._resident(e) else 0, "vram_est_mib": e.spec.vram_est_mib,
                "parked_bytes": e.parked_bytes if e.state == "parked" else 0,
                "vision": self._entry_has_vision(e),
            } for e in self.entries.values()}
            any_vision = any(m["vision"] for m in models.values())
            llms = [e for e in self.entries.values() if e.spec.kind == "llm"]
            failed = [e for e in llms if e.state == "error"
                      or (e.state in ("ready", "parked") and e.pool is not None and e.pool.all_retired())]
            resident_host_mib = sum(e.spec.effective_host_ram_mib() for e in self.entries.values()
                                    if self._resident(e))
            parked_ram_mib = self._parked_ram_mib()
        try:
            available: int | None = self._mem_available()
        except (RuntimeError, OSError):
            available = None
        budget = self.config.budget
        swap_used = self._safe_swap_used_mib()
        swap_growth, baseline_swap = self._swap_growth_with_baseline(swap_used)
        try:
            integrity_dict = self._cached_ram_integrity().to_dict()
        except Exception as exc:
            integrity_dict = {"available": False, "error": str(exc) or type(exc).__name__}
        host_ram_budget = {
            "mem_available_mib": available,
            "floor_mib": budget.mem_available_floor_mib,
            "warm_ram_budget_mib": budget.warm_ram_budget_mib,
            "swap_used_mib": swap_used,
            "baseline_swap_mib": baseline_swap,
            "swap_growth_mib": swap_growth,
            "max_swap_growth_mib": budget.max_swap_growth_mib,
            "resident_host_ram_mib": resident_host_mib,
            "parked_ram_mib": parked_ram_mib,
        }
        caps = dict(summary.get("capabilities") or {})
        if any_vision:
            caps["vision"] = True
        summary["capabilities"] = caps
        summary.update({
            "status": "error" if llms and len(failed) == len(llms) else "degraded" if failed else "ready",
            "mem_available_mib": available,
            "in_flight": sum(m["in_flight"] for m in models.values()),
            "models": models,
            "host_ram_integrity": integrity_dict,
            "host_ram_budget": host_ram_budget,
        })
        return summary

    # ReplicaPool facade --------------------------------------------------------------------------------------

    def _primary_pool(self) -> Any:
        with self._lock:
            default = self._default()
            return default.pool or next((e.pool for e in self.entries.values() if e.pool is not None), None)

    @property
    def primary(self) -> Any:
        """The default model's first replica, else any loaded one, else None while every model is cold."""
        pool = self._primary_pool()
        return None if pool is None else pool.primary

    @property
    def replicas(self) -> list[Any]:
        with self._lock:
            pools = [e.pool for e in self.entries.values() if e.pool is not None]
        return [r for pool in pools for r in pool.replicas]

    def all_retired(self) -> list[str]:
        """Model IDs when every LLM has failed, else []. Truthy exactly when ReplicaPool.all_retired() would be."""
        with self._lock:
            llms = [e for e in self.entries.values() if e.spec.kind == "llm"]
            if all(e.state == "error" or (e.state in ("ready", "parked") and e.pool is not None and e.pool.all_retired())
                   for e in llms):
                return [e.spec.id for e in llms]
            return []

    def stop_accepting(self) -> None:
        """Fail queued requests and refuse new loads, so shutdown waits only for running generations."""
        with self._lock:
            self._closing = True
        for gate in self._gates.values():
            gate.close()

    def close(self) -> None:
        """Stop every engine. Briefly waits for running requests, then closes the engine under any that are left."""
        self.stop_accepting()
        with self._load_lock:
            with self._changed:
                self._changed.wait_for(lambda: not any(e.in_flight for e in self.entries.values()), _CLOSE_DRAIN_S)
                busy = [f"{e.spec.id} ({e.in_flight})" for e in self.entries.values() if e.in_flight]
            if busy:
                # Their leases stay open. release() still settles each one, without touching a closed engine.
                print(f"[residency] WARNING closing engines under running requests: {', '.join(busy)}",
                      file=sys.stderr, flush=True)
            for entry in self.entries.values():
                with suppress(Exception):  # Logged and recorded by _unload. Still close the others.
                    self._unload(entry)
            with self._changed:
                self._changed.wait_for(lambda: all(e.closing is None for e in self.entries.values()), _CLOSE_JOIN_S)
