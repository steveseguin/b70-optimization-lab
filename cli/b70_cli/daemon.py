"""Local HTTP control daemon (b70d): multi-card worker pool, smart model router,
inline model+ctx ctxkeeper routing, live /admin/stats SSE telemetry, and built-in /ui dashboard."""
from __future__ import annotations

import collections
import hmac
import http.client
import json
import math
import os
import select
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .catalog import discover_models, entry_to_dict, qwen4_dflash_key, resolve_model
from .cli import validate_moe_host_gb, validate_xeh_path
from .dashboard import DASHBOARD_HTML
from .doctor import evaluate_hardware_fit
from .downloader import pull_model
from .hardware import WINDOWS, get_b70_home, report_to_dict, run_doctor, sample_gpus_with_telemetry
from .planner import (
    Inkling2Adapter,
    LaunchOptions,
    LaunchPlan,
    WorkerHandle,
    _is_minicpmo55_entry,
    _server_supports_flag,
    build_launch_plan,
    normalize_dflash_dir,
    normalize_draft,
    normalize_ple,
    parse_ctx_size,
    pick_free_port,
    preflight_mtp_weights_bundle,
    serving_flags,
    start_worker,
    stop_worker,
    validate_lora_args,
    validate_mtp_weights,
    validate_ple,
)

MAX_BODY_BYTES = 64 << 20
_SPEECH_PATHS = ("/v1/audio/speech", "/audio/speech")
_LIVE_SESSIONS = "/v1/audio/live/sessions"
_HOP_BY_HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade",
}
_WS_HANDSHAKE_TIMEOUT_S = 10.0
_WS_NON101_RELAY_TIMEOUT_S = 2.0
_WS_BUFFER_LIMIT_BYTES = 256 * 1024
_WS_READ_CHUNK_BYTES = 65536
_WS_BACKPRESSURE_TIMEOUT_S = 30.0
_WS_IDLE_TIMEOUT_S = 300.0
_WS_SELECT_POLL_S = 0.25


def _tunnel_websocket(
    client_sock: Any,
    upstream_sock: Any,
    closing_event: threading.Event,
    *,
    initial_to_client: bytes = b"",
    max_buffer_bytes: int = _WS_BUFFER_LIMIT_BYTES,
    read_chunk_bytes: int = _WS_READ_CHUNK_BYTES,
    backpressure_timeout_s: float = _WS_BACKPRESSURE_TIMEOUT_S,
    idle_timeout_s: float = _WS_IDLE_TIMEOUT_S,
    poll_interval_s: float = _WS_SELECT_POLL_S,
    select_fn: Any = select.select,
    clock_fn: Any = time.monotonic,
) -> str:
    """Bidirectional nonblocking TCP/WebSocket tunnel with strictly bounded per-direction buffers.

    Preserves exact byte order across partial sends, delays SHUT_WR until pending bytes drain,
    enforces per-direction backpressure and overall idle deadlines, and exits promptly when
    ``closing_event`` is set so managed daemon slots are never stranded by a stalled peer (#802).
    """
    max_buf = max(1, int(max_buffer_bytes))
    chunk_cap = max(1, int(read_chunk_bytes))
    try:
        client_sock.setblocking(False)
        upstream_sock.setblocking(False)
    except OSError:
        return "socket_error"

    now = clock_fn()
    last_activity = now
    # Direction state: [src, dst, pending_buf, eof_in, shutdown_sent, blocked_since]
    c2u: dict[str, Any] = {
        "src": client_sock,
        "dst": upstream_sock,
        "buf": bytearray(),
        "eof": False,
        "shut_wr": False,
        "blocked_since": None,
    }
    u2c: dict[str, Any] = {
        "src": upstream_sock,
        "dst": client_sock,
        "buf": bytearray(initial_to_client),
        "eof": False,
        "shut_wr": False,
        "blocked_since": now if initial_to_client else None,
    }
    dirs = (c2u, u2c)

    def _maybe_shutdown_wr(d: dict[str, Any]) -> None:
        if d["eof"] and not d["buf"] and not d["shut_wr"]:
            d["shut_wr"] = True
            try:
                d["dst"].shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _flush(d: dict[str, Any], ts: float) -> tuple[bool, bool]:
        """Try one nonblocking send from d['buf']. Returns (ok, made_progress)."""
        buf: bytearray = d["buf"]
        if not buf:
            d["blocked_since"] = None
            _maybe_shutdown_wr(d)
            return True, False
        try:
            sent = d["dst"].send(buf)
        except BlockingIOError:
            if d["blocked_since"] is None:
                d["blocked_since"] = ts
            return True, False
        except OSError:
            return False, False
        if sent <= 0:
            return False, False
        del buf[:sent]
        if buf:
            d["blocked_since"] = ts
        else:
            d["blocked_since"] = None
            _maybe_shutdown_wr(d)
        return True, True

    while not closing_event.is_set():
        if c2u["eof"] and not c2u["buf"] and u2c["eof"] and not u2c["buf"]:
            return "closed"

        rlist: list[Any] = []
        wlist: list[Any] = []
        xlist: list[Any] = []
        for d in dirs:
            if not d["eof"] and len(d["buf"]) < max_buf:
                rlist.append(d["src"])
            if d["buf"]:
                wlist.append(d["dst"])
        for sock in (client_sock, upstream_sock):
            if sock in rlist or sock in wlist:
                xlist.append(sock)
        if not rlist and not wlist:
            return "closed"

        now = clock_fn()
        wait_s = max(0.0, float(poll_interval_s))
        for d in dirs:
            bs = d["blocked_since"]
            if bs is not None:
                rem_bp = backpressure_timeout_s - (now - bs)
                if rem_bp <= 0.0:
                    return "backpressure_timeout"
                wait_s = min(wait_s, rem_bp)
        rem_idle = idle_timeout_s - (now - last_activity)
        if rem_idle <= 0.0:
            return "idle_timeout"
        wait_s = min(wait_s, rem_idle)

        try:
            readable, writable, errored = select_fn(rlist, wlist, xlist, wait_s)
        except (OSError, ValueError):
            return "select_error"
        if errored:
            return "socket_error"
        if closing_event.is_set():
            return "closing"

        ts = clock_fn()
        # Flush writable destinations first to preserve exact order and free buffer capacity.
        for d in dirs:
            if d["dst"] in writable and d["buf"]:
                ok, progressed = _flush(d, ts)
                if not ok:
                    return "peer_error"
                if progressed:
                    last_activity = ts

        # Read from readable sources strictly bounded by remaining buffer capacity.
        for d in dirs:
            if d["src"] not in readable or d["eof"]:
                continue
            room = max_buf - len(d["buf"])
            if room <= 0:
                continue
            try:
                data = d["src"].recv(min(chunk_cap, room))
            except BlockingIOError:
                continue
            except OSError:
                return "peer_error"
            if not data:
                d["eof"] = True
                _maybe_shutdown_wr(d)
                continue
            d["buf"].extend(data)
            last_activity = ts
            if d["blocked_since"] is None:
                d["blocked_since"] = ts
            ok, progressed = _flush(d, ts)
            if not ok:
                return "peer_error"
            if progressed:
                last_activity = ts

    return "closing"


def _is_live_audio(path: str) -> bool:
    return path == _LIVE_SESSIONS or path.startswith(_LIVE_SESSIONS + "/")


def _payload_bool(value: Any, field: str) -> bool:
    """Accept a JSON boolean or absent/null admin field and reject strings such as "false"."""
    if value is None:
        return False
    if type(value) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return value


def daemon_state_path(port: int | None = None) -> Path:
    d = get_b70_home() / "run"
    d.mkdir(parents=True, exist_ok=True)
    return d / ("daemon.json" if port is None else f"daemon-{port}.json")


def process_start_ticks(pid: int) -> int:
    """Process identity for stale state detection. Never use kill(pid, 0) on Windows."""
    if WINDOWS:
        import ctypes
        from ctypes import wintypes

        if not 0 < pid <= 0xffffffff:
            raise ValueError("Invalid Windows PID")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        raw = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not raw:
            code = ctypes.get_last_error()
            if code == 87:  # ERROR_INVALID_PARAMETER for an absent PID
                raise ProcessLookupError(pid)
            raise ctypes.WinError(code)
        handle = wintypes.HANDLE(raw)
        try:
            created, ended, system, user = (ctypes.c_uint64() for _ in range(4))
            if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(ended),
                                          ctypes.byref(system), ctypes.byref(user)):
                raise ctypes.WinError(ctypes.get_last_error())
            status = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(status)):
                raise ctypes.WinError(ctypes.get_last_error())
            if status.value != 259:  # STILL_ACTIVE
                raise ProcessLookupError(pid)
            return created.value
        finally:
            kernel.CloseHandle(handle)
    try:
        # comm (field 2) can contain spaces and parentheses. starttime is field 22.
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
    except FileNotFoundError:
        raise ProcessLookupError(pid) from None
    if fields[0] in (b"Z", b"X"):
        raise ProcessLookupError(pid)
    return int(fields[19])


def windows_stop_path(pid: int, ticks: int) -> Path:
    """A local stop request works across consoles and only addresses one process lifetime."""
    return daemon_state_path().with_name(f"stop-{pid}-{ticks}")


def _write_daemon_state(state: dict[str, Any]) -> None:
    # The last-started daemon remains the default for clients that omit --port.
    for path in (daemon_state_path(state["port"]), daemon_state_path()):
        tmp = path.with_suffix(f".{state['pid']}.tmp")
        try:
            tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def remove_daemon_state(state: dict[str, Any]) -> None:
    for path in (daemon_state_path(state["port"]), daemon_state_path()):
        try:
            if json.loads(path.read_text(encoding="utf-8")) == state:
                path.unlink(missing_ok=True)
        except (FileNotFoundError, ValueError):
            pass


@dataclass
class ManagedSlot:
    name: str
    handle: WorkerHandle
    in_flight: int = 0
    cors_origins: str | None = None


class SlotBusyError(RuntimeError):
    """A requested slot cannot be replaced while it is serving a completion."""


class DaemonClosingError(RuntimeError):
    """The daemon has stopped accepting new workers."""


def _configure_dashboard_launch(plan: LaunchPlan, payload: dict[str, Any], arch: str) -> None:
    """Apply explicit dashboard overrides to this worker's private launch plan."""
    if plan.backend == "llama-server":
        # The llama.cpp fallback has no Arcane P2P exchange or host prefix cache;
        # refuse non-default overrides rather than silently ignoring them.
        ignored = []
        if payload.get("p2p") not in (None, "", "auto"):
            ignored.append("p2p")
        if payload.get("host_cache_mb") is not None:
            ignored.append("host_cache_mb")
        if ignored:
            raise ValueError(f"{', '.join(ignored)} require a native Arcane engine; "
                             f"this model runs on the llama-server fallback")
    kv = payload.get("kv")
    if kv is not None:
        if plan.backend == "inkling2" and "--kv" not in plan.command:
            actual = "f16"
        else:
            flag = "-ctk" if plan.backend == "llama-server" else "--kv"
            actual = plan.command[plan.command.index(flag) + 1]
            if actual == "q8":
                actual = "q8_0"
        if kv != actual:
            raise ValueError(f"{plan.backend} uses {actual} KV at {plan.effective_quality} quality")

    if payload.get("host_cache_mb") is not None:
        mb = payload["host_cache_mb"]
        if type(mb) is not int or mb < 0:
            raise ValueError("host_cache_mb must be a nonnegative integer")
        plan.env["B70_HOST_CACHE_MB"] = str(mb)
        plan.env["B70_HOST_CACHE_SOURCE"] = "user_explicit"
        plan.env.pop("B70_HOST_CACHE_PLANNER_MB", None)
        eff_arch = arch or ("inkling2" if plan.backend == "inkling2" else "")
        if plan.backend == "inkling2" or str(eff_arch).strip().lower() in ("inkling2", "inkling2_loop"):
            if os.environ.get("INK_SNAP_MAX_MB", "") == "":
                plan.env.pop("INK_SNAP_MAX_MB", None)
            if os.environ.get("INK_SNAP", "") == "":
                plan.env.pop("INK_SNAP", None)
        cmd = plan.command
        if "--replica-cards" in cmd:
            n_rep = max(1, len([g for g in cmd[cmd.index("--replica-cards") + 1].split(";") if g.strip()]))
        elif "--replicas" in cmd:
            try:
                n_rep = max(1, int(cmd[cmd.index("--replicas") + 1]))
            except ValueError:
                n_rep = 1
        else:
            n_rep = 1
        kv_val = cmd[cmd.index("--kv") + 1] if "--kv" in cmd and cmd.index("--kv") + 1 < len(cmd) else ""
        from .planner import _append_warning, evaluate_plan_host_cache_budget
        hc_budget, hc_warn, hc_snap_env = evaluate_plan_host_cache_budget(
            n_rep,
            plan.env,
            arch=eff_arch,
            kv=kv_val,
            ctx=getattr(plan, "ctx", 0),
            ep_ranks=max(1, len(getattr(plan, "cards", ()) or ())),
        )
        for sk, sv in hc_snap_env.items():
            if plan.env.get(sk, "") == "":
                plan.env[sk] = sv
        if hc_budget is not None and hasattr(plan, "host_cache_budget"):
            plan.host_cache_budget = hc_budget
        if hasattr(plan, "quality_warning"):
            plan.quality_warning = _append_warning(plan.quality_warning, hc_warn)

    path = payload.get("dflash")
    depth = payload.get("dflash_spec")
    if path is None and depth is None:
        return
    cmd = plan.command
    if len(cmd) < 2 or Path(cmd[1]).name != "universal_server.py":
        raise ValueError("DFlash controls require the native universal server")
    flag = "--draft" if plan.backend == "inkling2" else "--dflash"
    if flag == "--dflash" and arch.lower() != "qwen4exp":
        raise ValueError("DFlash requires Inkling-2 or qwen4exp")
    if not payload.get("use_drafter", True):
        raise ValueError("DFlash cannot be combined with --no-drafter")
    if flag == "--dflash" and "--draft" in cmd:
        raise ValueError("--dflash cannot be combined with --draft")
    if (plan.env.get("B70_MTP_WEIGHTS") or "--mtp-weights" in cmd or "--mtp-adaptive" in cmd
            or ("--mtp" in cmd and int(cmd[cmd.index("--mtp") + 1]) > 0)):
        raise ValueError("DFlash cannot be combined with MTP")
    if "--lookup" in cmd and int(cmd[cmd.index("--lookup") + 1]) > 0:
        raise ValueError("DFlash cannot be combined with prompt lookup (--lookup)")
    slots = int(cmd[cmd.index("--slots") + 1]) if "--slots" in cmd else 1
    if slots > (1 if flag == "--draft" else 8):
        raise ValueError("Selected slot count is unsupported with DFlash")
    if path is not None:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("dflash must be a local drafter path")
        draft = Path(path).expanduser().resolve()
        if not (draft.is_file() if flag == "--draft" else draft.is_dir()):
            raise ValueError(f"Invalid {flag} path: {draft}")
        if flag in cmd:
            cmd[cmd.index(flag) + 1] = str(draft)
        elif _server_supports_flag(Path(cmd[1]), flag):
            if flag == "--dflash":
                # An older dashboard override can arrive after the MTP plan was built.
                mtp_label = "mtp=auto"
                if "--mtp" in cmd:
                    i = cmd.index("--mtp")  # Positive depths were rejected above.
                    mtp_label = "mtp=0"
                    del cmd[i:i + 2]
                label = f"dflash2={draft.name}"
                plan.topology_label = plan.topology_label.replace(mtp_label, label)
                plan.fidelity_badge += f" | {label}"
            cmd.extend([flag, str(draft)])
        else:
            raise ValueError(f"Installed Arcane bundle does not support {flag}")
    if depth is not None:
        if type(depth) is not int or not 1 <= depth <= 7 or flag not in cmd:
            raise ValueError("dflash_spec requires a DFlash drafter and a depth of 1..7")
        if "--dflash-spec" in cmd:
            cmd[cmd.index("--dflash-spec") + 1] = str(depth)
        elif "--spec" in cmd:
            cmd[cmd.index("--spec") + 1] = str(depth)
        elif _server_supports_flag(Path(cmd[1]), "--dflash-spec"):
            cmd.extend(["--dflash-spec", str(depth)])
        else:
            raise ValueError("Installed Arcane bundle does not support --dflash-spec")


class DaemonController:
    """Thread-safe multi-card controller owning a pool of concurrent model slots + smart routing."""

    def __init__(self, host: str, port: int, auto_switch: bool = False, max_in_flight: int = 0):
        self.host = host
        self.port = port
        self.auto_switch = auto_switch
        self.max_in_flight = max_in_flight
        # Lock order: _mutation_lock (slow admin load/unload/shutdown) -> lock (short route/slot registry) -> metrics_lock.
        # Route lookups, admission, /v1/models, /admin/status, and unaffected WS/HTTP requests ONLY take `lock`,
        # never `_mutation_lock`, so slow worker start/stop never stalls live unaffected routes (#810).
        self._mutation_lock = threading.RLock()
        self.lock = threading.RLock()
        self.closing = threading.Event()
        self.slots: dict[str, ManagedSlot] = {}
        self._reserved_cards: dict[int, str] = {}
        self._reserved_slots: set[str] = set()
        # Aliases & model IDs currently being unloaded/reloaded/loaded (phase -> str) or explicitly retired (#810).
        self._mutating_models: dict[str, str] = {}
        self._unloaded_models: set[str] = set()
        self._mutation_gen = 0
        self.primary_slot: str | None = None
        self.started_at = time.time()

        # Live request telemetry
        self.metrics_lock = threading.Lock()
        self.requests_total = 0
        self.requests_active = 0
        self.tokens_prompt_total = 0
        self.tokens_completion_total = 0
        self.last_ttft_ms: float | None = None
        self.last_decode_tps: float | None = None
        self.last_model: str | None = None
        self.recent_requests: collections.deque[dict[str, Any]] = collections.deque(maxlen=12)
        self._prev_gpu_energy: dict[str, tuple[float, int]] = {}
        self._hang_tracker = UpstreamHangTracker()

    def _ensure_open(self) -> None:
        if self.closing.is_set():
            raise DaemonClosingError("Daemon is shutting down")

    def _pop_dead_locked(self) -> list[WorkerHandle]:
        dead = [self.slots.pop(k).handle for k in list(self.slots) if not self.slots[k].handle.alive]
        if self.primary_slot not in self.slots:
            self.primary_slot = next(iter(self.slots), None)
        return dead

    @staticmethod
    def _stop_handles(handles: list[WorkerHandle]) -> None:
        for h in handles:
            stop_worker(h)

    def _prune_dead_locked(self) -> None:
        dead = self._pop_dead_locked()
        self._stop_handles(dead)

    def _slot_dict(self, s: ManagedSlot) -> dict[str, Any]:
        w = s.handle
        confirmed_badge = getattr(w, "confirmed_fidelity_badge", None)
        obs_kind = getattr(w, "observed_spec_kind", None)
        obs_depth = getattr(w, "observed_spec_depth", None)
        d = {
            "slot": s.name,
            "model": w.plan.model_id,
            "model_path": w.plan.model_path,
            "backend": w.plan.backend,
            "tier": w.plan.tier,
            "quality": w.plan.effective_quality,
            "requested_quality": w.plan.requested_quality,
            "fidelity_badge": confirmed_badge if isinstance(confirmed_badge, str) else w.plan.fidelity_badge,
            "quality_warning": w.plan.quality_warning,
            "profile": w.plan.profile,
            "cards": w.plan.cards,
            "vision_helper_card": w.plan.vision_helper_card,
            "topology": w.plan.topology_label,
            "ctx": w.plan.ctx,
            "concurrency": w.plan.concurrency,
            "upstream_url": w.base_url(),
            "ctxkeeper_url": w.ctxkeeper_url(),
            "pid": w.process.pid,
            "in_flight": s.in_flight,
            "log_path": str(w.log_path),
            "uptime_s": round(time.time() - w.started_at, 1),
        }
        if w.plan.host_cache_budget is not None:
            d["host_cache_budget"] = w.plan.host_cache_budget
        if isinstance(obs_kind, str):
            d["observed_spec_kind"] = obs_kind
        if type(obs_depth) is int:
            d["observed_spec_depth"] = obs_depth
        for attr, key in (
            ("observed_vision", "vision"),
            ("observed_audio", "native_audio"),
            ("observed_tts", "native_tts"),
            ("observed_token2wav", "native_token2wav"),
        ):
            val = getattr(w, attr, None)
            if isinstance(val, str) and val:
                d[key] = val
        obs_ms = getattr(w, "observed_max_slice_nums", None)
        if type(obs_ms) is int:
            d["vision_max_slice_nums_default"] = obs_ms
        obs_ovs = getattr(w, "observed_omni_video_streaming", None)
        if type(obs_ovs) is bool:
            d["omni_video_streaming"] = obs_ovs
        obs_nomni = getattr(w, "observed_native_omni", None)
        if type(obs_nomni) is bool:
            d["native_omni"] = obs_nomni
        lora_vals = getattr(w.plan, "lora", None)
        if lora_vals:
            d["lora"] = list(lora_vals)
        return d

    def begin_request(self, slot: ManagedSlot) -> bool:
        # Check object identity under the replacement lock: a switch might have
        # won the race between routing this request and reserving its worker.
        with self.lock:
            if self.slots.get(slot.name) is not slot:
                return False
            slot.in_flight += 1
            with self.metrics_lock:
                self.requests_active += 1
            return True

    def finish_request(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        ttft_ms: float | None,
        decode_tps: float | None,
        wall_s: float,
        via_ctxkeeper: bool,
        status_code: int,
        slot: ManagedSlot | None = None,
    ) -> None:
        if slot is not None:
            with self.lock:
                slot.in_flight = max(0, slot.in_flight - 1)
        with self.metrics_lock:
            self.requests_active = max(0, self.requests_active - 1)
            self.requests_total += 1
            self.tokens_prompt_total += max(0, prompt_tokens)
            self.tokens_completion_total += max(0, completion_tokens)
            if ttft_ms is not None:
                self.last_ttft_ms = round(ttft_ms, 1)
            if decode_tps is not None and decode_tps > 0:
                self.last_decode_tps = round(decode_tps, 2)
            self.last_model = model
            self.recent_requests.appendleft({
                "ts": time.strftime("%H:%M:%S"),
                "model": model,
                "slot": slot.name if slot else None,
                "status": status_code,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                "tok_s": round(decode_tps, 2) if decode_tps is not None else None,
                "wall_s": round(wall_s, 3),
                "ctxkeeper": via_ctxkeeper,
            })

    def metrics_snapshot(self) -> dict[str, Any]:
        with self.metrics_lock:
            return {
                "requests_total": self.requests_total,
                "requests_active": self.requests_active,
                "tokens_prompt_total": self.tokens_prompt_total,
                "tokens_completion_total": self.tokens_completion_total,
                "last_ttft_ms": self.last_ttft_ms,
                "last_decode_tps": self.last_decode_tps,
                "last_model": self.last_model,
                "recent": list(self.recent_requests),
            }

    def status(self, *, telemetry: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        with self.lock:
            dead = self._pop_dead_locked()
            slots_list = [self._slot_dict(s) for s in self.slots.values()]
            owners = {card: slot.name for slot in self.slots.values()
                      for card in slot.handle.plan.reserved_cards}
            for card, res_slot in self._reserved_cards.items():
                owners.setdefault(card, res_slot)
            active = self._slot_dict(self.slots[self.primary_slot]) if (self.primary_slot and self.primary_slot in self.slots) else None
        self._stop_handles(dead)

        doc = report_to_dict(run_doctor())
        # Native workers can own a slot without holding a legacy card lock.
        # Apply the same slot snapshot to both /admin/status and /admin/stats.
        gpus = doc["gpus"] if telemetry is None else telemetry
        for gpu in gpus:
            if gpu["index"] in owners:
                gpu["busy"] = True
                gpu["owner"] = gpu.get("owner") or owners[gpu["index"]]
        return {
            "status": "ok",
            "daemon": {
                "pid": os.getpid(),
                "host": self.host,
                "port": self.port,
                "auto_switch": self.auto_switch,
                "uptime_s": round(time.time() - self.started_at, 1),
            },
            "active": active,
            "slots": slots_list,
            "metrics": self.metrics_snapshot(),
            "hardware": {
                "b70_count": doc["b70_count"],
                "free_b70_cards": [c for c in doc["free_b70_cards"] if c not in owners],
                "gpus": gpus,
                "sycl_ok": doc["sycl_runtime"]["ok"],
                "sycl_runtime": doc["sycl_runtime"],
            },
        }

    def live_stats(self) -> dict[str, Any]:
        with self.metrics_lock:
            prev = dict(self._prev_gpu_energy)
        gpus, nxt = sample_gpus_with_telemetry(prev)
        with self.metrics_lock:
            self._prev_gpu_energy = nxt
        st = self.status(telemetry=gpus)
        st["timestamp"] = time.time()
        return st

    def _matches_mutating_locked(self, requested_model: str | None, *, ollama: bool = False) -> str | None:
        """Return active mutation phase ('loading'|'reloading'|'unloading') if requested_model is mutating."""
        if not requested_model or not self._mutating_models:
            return None
        req = requested_model.strip()
        if not req:
            return None
        req_base = req if ollama else req.removesuffix("-chat")
        for key in (req, req_base):
            if key in self._mutating_models:
                return self._mutating_models[key]
        if ollama:
            base = req.removesuffix(":latest")
            for k, phase in self._mutating_models.items():
                if k.removesuffix(":latest") == base:
                    return phase
        return None

    def _matches_unloaded_locked(self, requested_model: str | None, *, ollama: bool = False) -> bool:
        """Return True if requested_model explicitly names a retired/unloaded alias or model_id."""
        if not requested_model or not self._unloaded_models:
            return False
        req = requested_model.strip()
        if not req:
            return False
        req_base = req if ollama else req.removesuffix("-chat")
        if req in self._unloaded_models or req_base in self._unloaded_models:
            return True
        if ollama:
            base = req.removesuffix(":latest")
            return any(k.removesuffix(":latest") == base for k in self._unloaded_models)
        return False

    def mutating_state(self, requested_model: str | None, *, ollama: bool = False) -> str | None:
        """Thread-safe lookup of active load/reload/unload phase for an explicit model request (#810)."""
        with self.lock:
            return self._matches_mutating_locked(requested_model, ollama=ollama)

    def route_slot(self, requested_model: str | None, *, ollama: bool = False,
                   allow_fallback: bool = True) -> ManagedSlot | None:
        """Select best loaded slot by exact slot/model match (least-busy tie-break), else primary slot."""
        chosen: ManagedSlot | None = None
        with self.lock:
            dead = self._pop_dead_locked()
            if self.slots:
                if not requested_model:
                    chosen = self.slots.get(self.primary_slot) if self.primary_slot else next(iter(self.slots.values()))
                else:
                    req = requested_model.strip()
                    req_base = req if ollama else req.removesuffix("-chat")
                    # 1. Exact slot name match
                    if req in self.slots:
                        chosen = self.slots[req]
                    elif req_base in self.slots:
                        chosen = self.slots[req_base]
                    else:
                        # 2. Match by loaded model_id (least-busy across replicas!)
                        cands = [
                            s for s in self.slots.values()
                            if s.handle.plan.model_id in (req, req_base)
                        ]
                        if cands:
                            chosen = min(cands, key=lambda s: s.in_flight)
                        elif ollama:
                            base = req.removesuffix(":latest")
                            for slot in self.slots.values():
                                if slot.name.removesuffix(":latest") == base:
                                    chosen = slot
                                    break
                            if chosen is None:
                                cands = [s for s in self.slots.values() if s.handle.plan.model_id.removesuffix(":latest") == base]
                                if cands:
                                    chosen = min(cands, key=lambda s: s.in_flight)
                        # Never fall back to a sole unrelated worker when the target model is actively
                        # loading/reloading/unloading or was explicitly unloaded (#810).
                        if (
                            chosen is None
                            and allow_fallback
                            and len(self.slots) == 1
                            and not self.auto_switch
                            and self._matches_mutating_locked(req, ollama=ollama) is None
                            and not self._matches_unloaded_locked(req, ollama=ollama)
                        ):
                            chosen = next(iter(self.slots.values()))
        self._stop_handles(dead)
        return chosen

    def openai_models_list(self) -> dict[str, Any]:
        """Return OpenAI /v1/models listing all loaded slots (+ -chat and +ctx variants)."""
        now = int(time.time())
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        with self.lock:
            dead = self._pop_dead_locked()
            for s in self.slots.values():
                p = s.handle.plan
                names = [s.name]
                if p.model_id not in names:
                    names.append(p.model_id)
                if p.backend == "inkling2":
                    names.append(f"{p.model_id}-chat")
                if p.ctxkeeper_port:
                    names.append(f"{s.name}+ctx")
                    if f"{p.model_id}+ctx" not in names:
                        names.append(f"{p.model_id}+ctx")
                for nm in names:
                    if nm in seen:
                        continue
                    seen.add(nm)
                    items.append({
                        "id": nm,
                        "object": "model",
                        "created": now,
                        "owned_by": f"b70:{p.backend}",
                    })
        self._stop_handles(dead)
        return {"object": "list", "data": items}

    def ollama_tags(self) -> dict[str, Any]:
        """List each Ollama-capable worker under its model ID and public slot alias."""
        with self.lock:
            dead = self._pop_dead_locked()
            slots = list(self.slots.values())
        self._stop_handles(dead)
        models = {}
        for slot in slots:
            conn = http.client.HTTPConnection("127.0.0.1", slot.handle.plan.port, timeout=3)
            try:
                conn.request("GET", "/api/tags")
                with conn.getresponse() as resp:
                    if resp.status in (404, 405, 501):  # OpenAI-only worker
                        continue
                    if resp.status != 200:
                        raise OSError(f"Slot {slot.name} returned HTTP {resp.status} for /api/tags")
                    entries = json.load(resp)["models"]
                if entries:
                    for name in (slot.name, slot.handle.plan.model_id):
                        models.setdefault(name, {**entries[0], "name": name, "model": name})
            finally:
                conn.close()
        return {"models": list(models.values())}

    def ensure_model_for_autoswitch(
        self, model_id: str, *, ollama: bool = False
    ) -> tuple[ManagedSlot | None, str | None]:
        """Serialize auto-switch admission so concurrent misses for the same target re-check
        ready/mutating state under `_mutation_lock` and reuse the just-published worker (#810)."""
        with self._mutation_lock:
            self._ensure_open()
            mut_state = self.mutating_state(model_id, ollama=ollama)
            if mut_state is not None:
                return None, mut_state
            existing = self.route_slot(model_id)
            if existing is not None:
                return existing, None
            self.load_model({"model": model_id})
            return self.route_slot(model_id), None

    def load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_open()
        model_query = str(payload.get("model") or "").strip()
        if not model_query:
            raise ValueError("Missing 'model' field")
        spec_raw = payload.get("spec")
        if spec_raw is not None and (type(spec_raw) is not int or not 0 <= spec_raw <= 15):
            raise ValueError("spec must be an integer from 0 to 15")
        max_in_flight = payload.get("max_in_flight", self.max_in_flight)
        if type(max_in_flight) is not int or max_in_flight < 0:
            raise ValueError("max_in_flight must be a nonnegative integer")
        use_vision = payload.get("use_vision", "auto")
        if type(use_vision) is not bool and use_vision != "auto":
            raise ValueError("use_vision must be a boolean or 'auto'")

        raw_ple = payload.get("ple")
        norm_ple = normalize_ple(raw_ple) if raw_ple is not None else None
        entry = (
            resolve_model(model_query, allow_standalone_ple=norm_ple)
            if norm_ple is not None
            else resolve_model(model_query)
        )
        self._ensure_open()
        if not entry.local_path:
            raise FileNotFoundError(
                f"Model '{entry.id}' is not installed locally. Run 'b70 pull {entry.id}' first."
            )

        keep_existing = bool(payload.get("keep_existing", False))
        slot_name = str(payload.get("slot") or entry.id).strip()
        upstream_port = pick_free_port("127.0.0.1")
        cards_raw = payload.get("cards")
        cards = [int(c) for c in cards_raw] if cards_raw else None
        gpus_raw = payload.get("gpus")
        gpus = int(gpus_raw) if gpus_raw is not None else None
        ctx = parse_ctx_size(payload.get("ctx"))
        if ctx is not None and ctx < 1:
            raise ValueError("ctx must be a positive token count")
        ctx_per_sess = parse_ctx_size(payload.get("ctx_per_session")) or 8192

        ck_enabled = bool(payload.get("ctxkeeper", False))
        ck_port: int | None = None
        if ck_enabled:
            if payload.get("ctxkeeper_port"):
                ck_port = int(payload["ctxkeeper_port"])
            elif not keep_existing and not self.slots:
                ck_port = self.port + 100
            else:
                ck_port = pick_free_port("127.0.0.1")

        mtp_raw = payload.get("mtp")
        mtp_tau_raw = payload.get("mtp_tau")
        mtp_tau_cum_raw = payload.get("mtp_tau_cum")
        slots_raw = payload.get("slots")
        replicas_raw = payload.get("replicas")
        replica_cards_raw = payload.get("replica_cards")
        p2p_raw = payload.get("p2p")
        p2p_val = str(p2p_raw) if p2p_raw is not None else None
        if p2p_val is not None and p2p_val not in ("auto", "off"):
            raise ValueError(f"Invalid --p2p {p2p_val!r}; expected auto or off")
        embed_host_val = _payload_bool(payload.get("embed_host", False), "embed_host")
        moe_host_gb_raw = payload.get("moe_host_gb")
        moe_host_gb_val = None
        if moe_host_gb_raw is not None:
            if isinstance(moe_host_gb_raw, bool):
                raise ValueError("--moe-host-gb expects 'auto' or a non-negative number of GiB (0..4096)")
            moe_host_gb_val = validate_moe_host_gb(str(moe_host_gb_raw))
        xeh = payload.get("xeh")
        prefill_borrow = payload.get("prefill_borrow")
        kv = payload.get("kv")
        if kv is not None and kv not in ("f16", "q8_0", "fp4"):
            raise ValueError("kv must be f16, q8_0 or fp4")
        lora_specs = validate_lora_args(payload.get("lora"))
        use_lora_val = _payload_bool(payload.get("use_lora", True), "use_lora")
        if not use_lora_val and lora_specs:
            raise ValueError("--lora cannot be combined with --no-lora; pass only one")
        lookup_raw = payload.get("lookup")
        if lookup_raw is not None and (type(lookup_raw) is not int or not 0 <= lookup_raw <= 7):
            raise ValueError("lookup must be an integer from 0 to 7")
        raw_draft = normalize_draft(payload.get("draft"))
        raw_dflash = payload.get("dflash")
        if isinstance(raw_dflash, str):
            raw_dflash = raw_dflash.strip()
            if raw_dflash:
                payload = {**payload, "dflash": raw_dflash}
        depth = payload.get("dflash_spec")
        allow_deepseek_spec0_lookup = (
            spec_raw == 0
            and (entry.architecture or "").lower() == "deepseek41"
            and raw_draft is None
        )
        if lookup_raw and (raw_dflash or depth is not None or (spec_raw is not None and not allow_deepseek_spec0_lookup)):
            raise ValueError("lookup (prompt lookup) cannot be combined with dflash, dflash_spec or spec")
        if isinstance(raw_dflash, str) and qwen4_dflash_key(raw_dflash, allow_cwd_path=False):
            if (entry.architecture or "").lower() != "qwen4exp":
                raise ValueError("Named --dflash choices require a Qwen4 (qwen4exp) target model")
            raw_dflash = normalize_dflash_dir(
                raw_dflash,
                model_path=entry.local_path,
                architecture=entry.architecture,
                allow_cwd_path=False,
            )
            payload = {**payload, "dflash": raw_dflash}
        if raw_draft is not None and raw_dflash and str(raw_dflash).strip():
            dflash_resolved = str(Path(str(raw_dflash)).expanduser().resolve())
            if dflash_resolved != raw_draft:
                raise ValueError("Cannot specify conflicting 'draft' and 'dflash' paths in the same load request")
        # CLI callers validate explicit --dflash paths before posting. The older dashboard API
        # also accepts Inkling GGUFs and Qwen4 directories without HF metadata.
        dashboard_dflash = False
        if isinstance(raw_dflash, str) and raw_dflash.strip():
            path = Path(raw_dflash).expanduser()
            if entry.engine == "inkling2" and path.is_file():
                dashboard_dflash = True
            elif (entry.engine == "b70-universal" and entry.architecture == "qwen4exp"
                  and path.is_dir() and not (path / "config.json").exists()):
                dashboard_dflash = True
                # Do not auto-select a sibling over an explicit dashboard path.
                entry = replace(entry, drafter_path=None)
        opts = LaunchOptions(
            quality=str(payload.get("quality") or ("balanced" if kv in ("q8_0", "fp4") else "lossless")),
            kv=kv if kv is not None and (
                kv == "fp4"
                or Inkling2Adapter.supports(entry)
                or (entry.architecture or "").lower() in ("deepseek41", "muse-glimmer")
                or _is_minicpmo55_entry(entry)
            ) else None,
            strict_quality=bool(payload.get("strict_quality", False)),
            tool_dialect=payload.get("tool_dialect", "auto"),
            strict_params=payload.get("strict_params", False),
            profile=str(payload.get("profile") or "single"),
            gpus=gpus,
            cards=cards,
            ctx=ctx,
            concurrency=int(payload.get("concurrency") or 32),
            ctx_per_session=ctx_per_sess,
            host="127.0.0.1",
            port=upstream_port,
            use_drafter=bool(payload.get("use_drafter", True)),
            use_vision=use_vision,
            use_omni=_payload_bool(payload.get("use_omni", False), "use_omni"),
            max_slice_nums=payload.get("max_slice_nums"),
            ctxkeeper=ck_enabled,
            ctxkeeper_port=ck_port,
            ctxkeeper_budget=int(payload.get("ctxkeeper_budget") or 24576),
            ctxkeeper_recipe=str(payload.get("ctxkeeper_recipe") or "agent"),
            mtp=int(mtp_raw) if mtp_raw is not None else None,
            # Validate before a switch or same-name load stops the existing worker.
            mtp_weights=validate_mtp_weights(entry, payload.get("mtp_weights")),
            ple=validate_ple(entry, payload.get("ple")),
            draft=raw_draft,
            dflash=None if dashboard_dflash else raw_dflash,
            dflash_spec=None if dashboard_dflash else depth,
            spec=spec_raw,
            lookup=lookup_raw,
            mtp_adaptive=bool(payload.get("mtp_adaptive", False)),
            mtp_tau=float(mtp_tau_raw) if mtp_tau_raw is not None else None,
            mtp_tau_cum=float(mtp_tau_cum_raw) if mtp_tau_cum_raw is not None else None,
            slots=int(slots_raw) if slots_raw is not None else None,
            replicas=int(replicas_raw) if replicas_raw is not None else 1,
            replica_cards=str(replica_cards_raw) if replica_cards_raw else None,
            p2p=p2p_val,
            embed_host=embed_host_val,
            moe_host_gb=moe_host_gb_val,
            xeh=validate_xeh_path(xeh) if xeh is not None else None,
            prefill_borrow=_payload_bool(prefill_borrow, "prefill_borrow") if prefill_borrow is not None else None,
            vision_helper=payload.get("vision_helper"),
            vision_helper_card=payload.get("vision_helper_card"),
            vision_helper_mode=str(payload.get("vision_helper_mode") or "auto"),
            audio_helper=payload.get("audio_helper"),
            video_audio=_payload_bool(payload.get("video_audio", False), "video_audio"),
            tts_helper=payload.get("tts_helper"),
            tts_helper_idle_ttl=payload.get("tts_helper_idle_ttl"),
            cors_origins=payload.get("cors_origins"),
            prefix_cache_dir=payload.get("prefix_cache_dir"),
            prefix_cache_max_bytes=payload.get("prefix_cache_max_bytes"),
            lora=lora_specs,
            use_lora=use_lora_val,
        )
        if opts.vision_helper is not None and not isinstance(opts.vision_helper, str):
            raise ValueError("vision_helper must be a string")
        if opts.audio_helper is not None and not isinstance(opts.audio_helper, str):
            raise ValueError("audio_helper must be a string")
        if opts.ctxkeeper and (opts.ctxkeeper_budget < 1 or opts.ctxkeeper_recipe not in ("agent", "qwen")):
            raise ValueError("ctxkeeper requires a positive budget and an agent or qwen recipe")
        # Serialize admin load/unload/shutdown mutations on _mutation_lock while keeping the
        # route/admission registry lock (`self.lock`) short-held so unaffected live routes stay
        # responsive throughout slow stop_worker / start_worker I/O (#810).
        with self._mutation_lock:
            self._ensure_open()
            serving_flags(entry, opts)  # Validate the replacement before stopping a loaded model.
            if opts.mtp_weights is not None:
                preflight_mtp_weights_bundle(entry)
            dead_handles: list[WorkerHandle] = []
            try:
                with self.lock:
                    self._ensure_open()
                    dead_handles = self._pop_dead_locked()
                    replacing = [s for s in self.slots.values() if not keep_existing or s.name == slot_name]
                    busy = [s.name for s in replacing if s.in_flight]
                    if busy:
                        raise SlotBusyError(f"Wait for active requests to drain on: {', '.join(busy)}")
                    released_cards = {c for s in replacing for c in s.handle.plan.reserved_cards}
                    retained_cards = {
                        c for s in self.slots.values() if keep_existing and s.name != slot_name
                        for c in s.handle.plan.reserved_cards
                    } | set(self._reserved_cards)
            finally:
                self._stop_handles(dead_handles)

            doc = run_doctor()
            free_arc = getattr(doc, "free_supported_arc_cards", None)
            available = (set(free_arc if free_arc is not None else doc.free_b70_cards) | released_cards) - retained_cards
            plan = handle = None
            reserved_cards_this_call: list[int] = []
            reserved_slot_this_call = False
            mutating_keys_this_call: set[str] = set()
            retired_keys_this_call: set[str] = set()
            my_gen = 0
            try:
                plan = build_launch_plan(entry, opts, free_cards=sorted(available))
                if opts.mtp not in (None, 0) and plan.backend != "b70-universal":
                    raise ValueError("MTP requires a native Arcane universal model")
                if retained_cards.intersection(plan.reserved_cards):
                    raise ValueError("Selected cards are in use by another loaded slot")
                _configure_dashboard_launch(plan, payload, entry.architecture or "")
                if max_in_flight:
                    cmd = plan.command
                    if (len(cmd) < 2 or Path(cmd[1]).name != "universal_server.py"
                            or not _server_supports_flag(Path(cmd[1]), "--max-in-flight")):
                        raise ValueError("--max-in-flight requires an Arcane universal server that supports it")
                    cmd.extend(["--max-in-flight", str(max_in_flight)])
                wait_ready_s = float(payload.get("timeout_s") or 300.0)

                # Atomically retire only affected slots & reserve target cards/slot/model IDs under short registry lock.
                to_stop: list[ManagedSlot] = []
                with self.lock:
                    self._ensure_open()
                    replacing_now = [s for s in self.slots.values() if not keep_existing or s.name == slot_name]
                    busy_now = [s.name for s in replacing_now if s.in_flight]
                    if busy_now:
                        raise SlotBusyError(f"Wait for active requests to drain on: {', '.join(busy_now)}")
                    phase = "reloading" if replacing_now else "loading"
                    for old in replacing_now:
                        del self.slots[old.name]
                        to_stop.append(old)
                        for old_key in (old.name, old.handle.plan.model_id):
                            if old_key:
                                retired_keys_this_call.add(old_key)
                                mutating_keys_this_call.add(old_key)
                    for new_key in (slot_name, plan.model_id, entry.id):
                        if new_key:
                            mutating_keys_this_call.add(new_key)
                    for mk in mutating_keys_this_call:
                        self._mutating_models[mk] = phase
                    if self.primary_slot not in self.slots:
                        self.primary_slot = next(iter(self.slots), None)
                    for c in plan.reserved_cards:
                        self._reserved_cards[c] = slot_name
                        reserved_cards_this_call.append(c)
                    self._reserved_slots.add(slot_name)
                    reserved_slot_this_call = True
                    self._mutation_gen += 1
                    my_gen = self._mutation_gen

                # Perform all slow stop/start I/O completely outside `self.lock`.
                for old in to_stop:
                    stop_worker(old.handle)
                if to_stop:
                    time.sleep(0.3)

                if plan.quality_warning:
                    print(f"[b70d] WARNING: {plan.quality_warning}", file=sys.stderr, flush=True)
                print(
                    f"[b70d] Loading slot '{slot_name}' ({plan.model_id}) via {plan.backend} "
                    f"({plan.topology_label}) [{plan.fidelity_badge}]...",
                    file=sys.stderr,
                    flush=True,
                )
                self._ensure_open()
                handle = start_worker(plan, wait_ready_s=wait_ready_s, check_cancelled=self._ensure_open)
                self._ensure_open()
                print(
                    f"[b70d] Ready slot '{slot_name}' on upstream {handle.base_url()}"
                    + (f" (ctxkeeper: {handle.ctxkeeper_url()}, inline: {slot_name}+ctx)" if handle.ctxkeeper_url() else ""),
                    file=sys.stderr,
                    flush=True,
                )
                with self.lock:
                    self._ensure_open()
                    if self._mutation_gen != my_gen:
                        raise DaemonClosingError("Slot reservation superseded during load")
                    self.slots[slot_name] = ManagedSlot(name=slot_name, handle=handle, cors_origins=opts.cors_origins)
                    for c in reserved_cards_this_call:
                        if self._reserved_cards.get(c) == slot_name:
                            self._reserved_cards.pop(c, None)
                    reserved_cards_this_call.clear()
                    if reserved_slot_this_call:
                        self._reserved_slots.discard(slot_name)
                        reserved_slot_this_call = False
                    for mk in mutating_keys_this_call:
                        self._mutating_models.pop(mk, None)
                    active_new_keys = {k for k in (slot_name, plan.model_id, entry.id) if k}
                    self._unloaded_models.difference_update(active_new_keys)
                    # Any retired alias/model_id not replaced by this new slot stays tombstoned (#810).
                    still_retired = retired_keys_this_call - active_new_keys
                    if still_retired:
                        self._unloaded_models.update(still_retired)
                    mutating_keys_this_call.clear()
                    if self.primary_slot is None or not keep_existing:
                        self.primary_slot = slot_name
            except BaseException:
                with self.lock:
                    for c in reserved_cards_this_call:
                        if self._reserved_cards.get(c) == slot_name:
                            self._reserved_cards.pop(c, None)
                    if reserved_slot_this_call:
                        self._reserved_slots.discard(slot_name)
                    for mk in mutating_keys_this_call:
                        self._mutating_models.pop(mk, None)
                    # Tombstone both retired slots and failed first-loads so a sole unrelated survivor
                    # (now or loaded later) never silently absorbs requests for this failed target (#810).
                    active_keys = {
                        k for s in self.slots.values()
                        for k in (s.name, s.handle.plan.model_id) if k
                    }
                    failed_keys = (
                        mutating_keys_this_call
                        | retired_keys_this_call
                        | {k for k in (slot_name, entry.id) if k}
                    ) - active_keys
                    if failed_keys:
                        self._unloaded_models.update(failed_keys)
                    if self.primary_slot not in self.slots:
                        self.primary_slot = next(iter(self.slots), None)
                if handle is not None:
                    stop_worker(handle)
                elif plan is not None:
                    plan.cleanup_temp_files()
                raise
        return self.status()

    def _pop_all_slots_locked(self) -> list[ManagedSlot]:
        popped = list(self.slots.values())
        self.slots.clear()
        self.primary_slot = None
        return popped

    def unload_model(self, slot: str | None = None, unload_all: bool = False) -> dict[str, Any]:
        with self._mutation_lock:
            to_stop: list[ManagedSlot] = []
            unloading_keys: set[str] = set()
            with self.lock:
                if unload_all or not slot:
                    to_stop = self._pop_all_slots_locked()
                else:
                    target = self.slots.pop(slot, None)
                    if target is None:
                        # Try matching by model_id
                        for k, s in list(self.slots.items()):
                            if s.handle.plan.model_id == slot:
                                target = self.slots.pop(k)
                                break
                    if target is None:
                        raise KeyError(f"Slot '{slot}' is not loaded. Active slots: {list(self.slots)}")
                    to_stop = [target]
                    if self.primary_slot == target.name:
                        self.primary_slot = next(iter(self.slots), None)
                for s in to_stop:
                    for k in (s.name, s.handle.plan.model_id):
                        if k:
                            unloading_keys.add(k)
                            self._mutating_models[k] = "unloading"
            try:
                for s in to_stop:
                    print(f"[b70d] Unloading slot '{s.name}' ({s.handle.plan.model_id})...", file=sys.stderr, flush=True)
                    stop_worker(s.handle)
            finally:
                with self.lock:
                    for k in unloading_keys:
                        self._mutating_models.pop(k, None)
                    # Keep tombstones across unload_all so a subsequent unrelated sole slot
                    # cannot reopen previously retired aliases (#810).
                    if unloading_keys:
                        self._unloaded_models.update(unloading_keys)
        return self.status()

    def shutdown(self) -> None:
        # Wake a load polling readiness while holding the mutation lock.
        self.closing.set()
        with self._mutation_lock:
            with self.lock:
                self._mutation_gen += 1
                self._reserved_cards.clear()
                self._reserved_slots.clear()
                self._mutating_models.clear()
                self._unloaded_models.clear()
                to_stop = self._pop_all_slots_locked()
            for s in to_stop:
                print(f"[b70d] Unloading slot '{s.name}' ({s.handle.plan.model_id})...", file=sys.stderr, flush=True)
                stop_worker(s.handle)


def _request_intent(body: bytes | None, header_val: str | None, *, ollama: bool = False,
                    speech: bool = False) -> tuple[bool, bytes | None, str, bool]:
    """Decode the body once. A speech model is never a chat routing hint."""
    want_ck = (header_val or "").strip().lower() in ("1", "true", "yes", "on")
    default = (want_ck and not speech, body, "", False)
    if not body:
        return default
    try:
        obj = json.loads(body.decode("utf-8"))
    except Exception:
        return default
    if not isinstance(obj, dict):
        return default
    stream = obj.get("stream", ollama) is True
    if speech:
        return False, body, "", stream
    m = str(obj.get("model") or (obj.get("name") if ollama else "") or "")
    req_model = m
    if m.endswith("+ctx"):
        want_ck = True
        obj["model"] = m[:-4]
        req_model = obj["model"]
        body = json.dumps(obj).encode("utf-8")
    return want_ck, body, req_model, stream


def _upstream_read_timeout(plan: LaunchPlan, environ: dict[str, str] | None = None) -> float:
    """Match b70d upstream HTTP read timeout to universal_server's context-aware prefill stall budget.

    Keeps the existing 600s default for standard contexts (<512K) and scales >= 1260s for >=512K
    contexts (or explicit B70_PREFILL_STALL_TIMEOUT + 60s) so b70d never cuts off healthy 1M prefills.
    """
    timeout = 600.0
    ctx = getattr(plan, "ctx", 0)
    if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx >= 524288:
        timeout = max(timeout, 1260.0)
    env_src = os.environ if environ is None else environ
    plan_env = getattr(plan, "env", None) or {}
    for key in ("B70_PREFILL_STALL_TIMEOUT", "B70_SERVER_PREFILL_STALL_TIMEOUT"):
        raw = plan_env.get(key) or env_src.get(key)
        if raw:
            try:
                val = float(str(raw).strip())
                if val > 0 and val == val and val != float("inf"):
                    timeout = max(timeout, val + 60.0)
            except ValueError:
                pass
    return timeout


def _env_positive_float(name: str, plan: Any, default: float | None, environ: dict[str, str] | None = None) -> float | None:
    env_src = os.environ if environ is None else environ
    plan_env = getattr(plan, "env", None) or {}
    raw = env_src.get(name) if env_src.get(name) not in (None, "") else plan_env.get(name)
    if raw in (None, ""):
        return default
    try:
        val = float(str(raw).strip())
        if math.isfinite(val) and val > 0.0:
            return val
    except ValueError:
        pass
    return default


def _proxy_timeouts(plan: Any, environ: dict[str, str] | None = None) -> tuple[float, float, float]:
    """Return (connect_timeout_s, first_byte_timeout_s, stream_idle_timeout_s)."""
    base_read = _upstream_read_timeout(plan, environ=environ)
    connect_s = _env_positive_float("B70_PROXY_CONNECT_TIMEOUT_S", plan, 5.0, environ=environ) or 5.0
    first_byte_s = _env_positive_float("B70_PROXY_FIRST_BYTE_TIMEOUT_S", plan, base_read, environ=environ) or base_read
    stream_idle_s = _env_positive_float("B70_PROXY_STREAM_IDLE_TIMEOUT_S", plan, base_read, environ=environ) or base_read
    return connect_s, first_byte_s, stream_idle_s


def _hang_tracker_settings(environ: dict[str, str] | None = None) -> tuple[int, float]:
    """Return (trip_count, cooldown_s) for upstream hang circuit-breaker isolation."""
    env_src = os.environ if environ is None else environ
    trip = 2
    raw_trip = env_src.get("B70_PROXY_HANG_TRIP_COUNT")
    if raw_trip not in (None, ""):
        try:
            n = int(str(raw_trip).strip())
            if n >= 1:
                trip = n
        except ValueError:
            pass
    cooldown = 15.0
    raw_cd = env_src.get("B70_PROXY_HANG_COOLDOWN_S")
    if raw_cd not in (None, ""):
        try:
            v = float(str(raw_cd).strip())
            if math.isfinite(v) and v > 0.0:
                cooldown = v
        except ValueError:
            pass
    return trip, cooldown


class UpstreamHangTracker:
    """Thread-safe consecutive-hang circuit breaker keyed per worker instance."""

    def __init__(self, clock_fn: Any = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._clock = clock_fn
        # key -> (consecutive_hangs, open_until_monotonic)
        self._state: dict[Any, tuple[int, float]] = {}

    def check_open(self, key: Any) -> tuple[bool, float]:
        now = self._clock()
        with self._lock:
            entry = self._state.get(key)
            if entry is None:
                return False, 0.0
            count, open_until = entry
            if open_until > now:
                return True, open_until - now
            if open_until > 0.0:
                # Cooldown expired: allow one half-open probe while remembering prior state.
                self._state[key] = (count, 0.0)
            return False, 0.0

    def record_hang(self, key: Any, *, trip_count: int = 2, cooldown_s: float = 15.0) -> bool:
        now = self._clock()
        with self._lock:
            prev_count, _ = self._state.get(key, (0, 0.0))
            count = prev_count + 1
            tripped = count >= max(1, trip_count)
            open_until = (now + cooldown_s) if tripped else 0.0
            self._state[key] = (count, open_until)
            return tripped

    def record_success(self, key: Any) -> None:
        with self._lock:
            self._state.pop(key, None)


def _abort_socket(sock: Any) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _watch_stream(client: socket.socket, upstream: socket.socket, done: threading.Event) -> None:
    """Wake getresponse/read1 on downstream EOF, even during a silent prefill or PCM pause."""
    while not done.wait(0.05):
        try:
            if not select.select([client], [], [], 0)[0]:
                continue
            if client.recv(1, socket.MSG_PEEK):
                return  # Never consume a pipelined request.
        except ValueError:
            return  # Socket outside select's descriptor range. Keep ordinary write-error handling.
        except OSError:
            pass
        if not done.is_set():
            done.set()
            try:
                upstream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        return


_DASHBOARD_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_admin_mutation(path_only: str) -> bool:
    return path_only.startswith("/admin/") or path_only == "/v1/admin/load"


def make_handler(ctrl: DaemonController, api_key: str | None = None):
    expected_key = api_key.encode() if api_key else None
    hang_tracker = getattr(ctrl, "_hang_tracker", None)
    if not isinstance(hang_tracker, UpstreamHangTracker):
        hang_tracker = UpstreamHangTracker()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60
        admission_rejected = False

        def _server_port(self) -> int:
            addr = getattr(getattr(self, "server", None), "server_address", None)
            if isinstance(addr, tuple) and len(addr) >= 2 and isinstance(addr[1], int):
                return addr[1]
            return int(getattr(ctrl, "port", 8001))

        def _check_admin_origin(self) -> bool:
            origins = self.headers.get_all("Origin", [])
            if not origins:
                return True
            if len(origins) != 1:
                self._send_json(403, {"error": "Cross-origin admin request rejected"})
                return False
            origin = origins[0].strip()
            if not origin:
                self._send_json(403, {"error": "Cross-origin admin request rejected"})
                return False
            try:
                parsed = urlsplit(origin)
                origin_port = parsed.port
            except ValueError:
                self._send_json(403, {"error": "Cross-origin admin request rejected"})
                return False
            if (
                parsed.scheme != "http"
                or parsed.hostname not in _LOOPBACK_HOSTS
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path != ""
                or parsed.query != ""
                or parsed.fragment != ""
                or (origin_port or 80) != self._server_port()
            ):
                self._send_json(403, {"error": "Cross-origin admin request rejected"})
                return False
            return True

        def _check_admin_content_type(self) -> bool:
            cts = self.headers.get_all("Content-Type", [])
            if len(cts) != 1 or self.headers.get_content_type() != "application/json":
                self._send_json(415, {"error": "Content-Type must be application/json"})
                return False
            return True

        def parse_request(self) -> bool:
            # OPTIONS has no model body. Use the primary slot until we route an actual request.
            self.cors_slot = ctrl.slots.get(ctrl.primary_slot) if isinstance(ctrl, DaemonController) else None
            if not super().parse_request():
                return False
            path_only = urlsplit(self.path).path
            if (
                expected_key is None
                or self.command == "OPTIONS"
                or (self.command == "GET" and path_only in ("/health", "/ui", "/ui/"))
            ):
                return True
            credentials = self.headers.get_all("Authorization", [])
            if len(credentials) == 1:
                scheme, _, token = credentials[0].partition(" ")
                if scheme.lower() == "bearer" and hmac.compare_digest(token.encode(), expected_key):
                    return True
            self._send_json(401, {"error": {"message": "A valid bearer token is required.",
                                            "type": "authentication_error"}})
            return False

        def log_message(self, fmt: str, *args) -> None:
            pass

        def end_headers(self) -> None:
            # The browser inference API is cross-origin. Model management is same-origin.
            path_only = urlsplit(getattr(self, "path", "")).path
            if ((path_only.startswith(("/v1/", "/api/", "/audio/")) and not path_only.startswith("/v1/admin/"))
                    or path_only == "/health"):
                origins = getattr(self.cors_slot, "cors_origins", None) or os.environ.get("ARCANE_CORS_ORIGINS", "*")
                allowed = "*"
                if origins.strip() != "*":
                    self.send_header("Vary", "Origin")
                    origin = getattr(self, "headers", {}).get("Origin")
                    allowed = origin if origin in {item.strip() for item in origins.split(",")} else None
                if allowed:
                    live_audio = _is_live_audio(path_only)
                    self.send_header("Access-Control-Allow-Origin", allowed)
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"
                                     + (", DELETE" if live_audio else ""))
                    self.send_header("Access-Control-Allow-Headers",
                                     "Content-Type, Authorization, X-Arcane-Session, X-Arcane-Session-Id, "
                                     "X-Session-Id, X-OpenAI-Session-Id"
                                     + (", X-Turn-Id, X-Audio-Language" if live_audio else ""))
                    self.send_header("Access-Control-Expose-Headers",
                                     "X-B70-Slot, X-B70-Model, X-Arcane-Replica, X-Arcane-Session, X-Arcane-Prefix-Restored, "
                                     "X-Arcane-Warning, X-Arcane-Max-Slice-Nums, X-Arcane-Vision-Rows, "
                                     "X-Arcane-Vision-Cached, X-Arcane-Vision-Chunks, X-Arcane-Vision-Encode-Ms, "
                                     "X-Arcane-Vision-Vit-Ms, "
                                     "X-Arcane-Audio-Sample-Rate, X-Arcane-Audio-Channels, X-Arcane-Audio-Sample-Format, "
                                     "X-Arcane-Audio-Voice, X-Arcane-Audio-Backend"
                                     + (", Retry-After" if live_audio or self.admission_rejected else "")
                                     + (", X-Arcane-Admission" if self.admission_rejected else ""))
            super().end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _send_json(self, code: int, obj: Any, *, extra_headers: dict[str, str] | None = None) -> None:
            if urlsplit(self.path).path.startswith("/api/") and code >= 400 and isinstance(obj.get("error"), dict):
                obj = {"error": obj["error"]["message"]}
            raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
            self.send_response(code)
            if code == 401:
                self.send_header("WWW-Authenticate", "Bearer")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, code: int, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", _DASHBOARD_CSP)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def handle_expect_100(self) -> bool:
            # Defer POST's Continue until after authentication and length checks.
            return self.command == "POST" or super().handle_expect_100()

        def _read_body(self) -> bytes | None:
            if "Transfer-Encoding" in self.headers:
                self._send_json(400, {"error": "Unsupported Transfer-Encoding. Send Content-Length instead."})
                return None
            lengths = self.headers.get_all("Content-Length", [])
            value = lengths[0].strip(" \t") if lengths else "0"
            if len(lengths) > 1 or not value.isascii() or not value.isdecimal():
                self._send_json(400, {"error": "Content-Length must be a single nonnegative integer"})
                return None
            # Bound the decimal conversion even for very long numeric headers.
            digits = value.lstrip("0") or "0"
            if len(digits) > len(str(MAX_BODY_BYTES)) or int(digits) > MAX_BODY_BYTES:
                self._send_json(413, {"error": "Request body exceeds the 64 MiB limit"})
                return None
            length = int(digits)
            # Leave room for base64 and metadata without buffering a file-sized live frame.
            path_only = urlsplit(self.path).path
            if length > 128 * 1024 and _is_live_audio(path_only):
                self._send_json(413, {"error": {"message": "Live audio request exceeds 128 KiB"}})
                return None
            if length > 512 * 1024 and path_only in _SPEECH_PATHS:
                self._send_json(413, {"error": {"message": "Speech request exceeds 512 KiB"}})
                return None
            if self.request_version >= "HTTP/1.1" and self.headers.get("Expect", "").lower() == "100-continue":
                super().handle_expect_100()
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._send_json(400, {"error": "Truncated request body. Received fewer bytes than Content-Length."})
                return None
            return raw

        def _stream_stats_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            closing = getattr(ctrl, "closing", None)
            is_event = isinstance(closing, threading.Event)
            try:
                while not (is_event and closing.is_set()):
                    snap = ctrl.live_stats()
                    payload = f"data: {json.dumps(snap)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                    if is_event:
                        if closing.wait(1.0):
                            break
                    else:
                        time.sleep(1.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _proxy(self, method: str, body: bytes | None = None, slot_override: ManagedSlot | None = None,
                   upstream_path: str | None = None) -> None:
            path_only = urlsplit(self.path).path
            is_completion = method == "POST" and path_only in (
                "/v1/chat/completions", "/v1/completions", "/v1/messages", "/api/chat", "/api/generate",
            )
            # Speech model names select a voice backend, never a language model slot.
            speech = method == "POST" and path_only in _SPEECH_PATHS
            # Protect the primary worker during each live operation. Forward PCM,
            # JSON and query parameters verbatim, outside generation routing.
            live_audio = method in ("POST", "DELETE") and _is_live_audio(path_only)
            track_request = is_completion or speech or live_audio or (method == "POST" and path_only in (
                "/v1/audio/transcriptions", "/audio/transcriptions", "/v1/sessions/checkpoints",
            ))
            ollama = path_only.startswith("/api/")
            model_route = is_completion or (method == "POST" and path_only == "/api/show")
            want_ck, body, req_model, streaming = (
                _request_intent(body, self.headers.get("X-B70-CtxKeeper"), ollama=ollama, speech=speech)
                if model_route or speech
                else (False, body, "", False)
            )

            if slot_override:
                slot = slot_override
            elif ollama:
                slot = ctrl.route_slot(req_model, ollama=True)
            else:
                slot = ctrl.route_slot(req_model if model_route else None)

            # Never auto-switch or fall back to an unrelated worker when the explicit target is mutating (#810).
            if model_route and req_model and slot is None:
                mut_state = ctrl.mutating_state(req_model, ollama=ollama) if hasattr(ctrl, "mutating_state") else None
                if mut_state is not None:
                    self._send_json(
                        503,
                        {
                            "error": {
                                "message": f"Model '{req_model}' is currently {mut_state}; retry shortly.",
                                "type": "service_unavailable",
                                "code": f"model_{mut_state}",
                            }
                        },
                        extra_headers={"Retry-After": "2"},
                    )
                    return

            # Optional auto-switch when requested model isn't currently loaded (may intentionally
            # reload an explicitly unloaded model, but never interrupts an active mutation and
            # serializes concurrent misses for the same target so it is loaded only once, #810).
            if is_completion and req_model and slot is None and ctrl.auto_switch:
                req_base = req_model.removesuffix(":latest" if ollama else "-chat")
                try:
                    entry = resolve_model(req_base)
                    if entry.local_path:
                        if hasattr(ctrl, "ensure_model_for_autoswitch"):
                            slot, mut_state_id = ctrl.ensure_model_for_autoswitch(entry.id, ollama=ollama)
                        else:
                            mut_state_id = ctrl.mutating_state(entry.id, ollama=ollama) if hasattr(ctrl, "mutating_state") else None
                            if mut_state_id is None:
                                slot = ctrl.route_slot(entry.id)
                                if slot is None:
                                    ctrl.load_model({"model": entry.id})
                                    slot = ctrl.route_slot(entry.id)
                        if mut_state_id is not None:
                            self._send_json(
                                503,
                                {
                                    "error": {
                                        "message": f"Model '{req_model}' is currently {mut_state_id}; retry shortly.",
                                        "type": "service_unavailable",
                                        "code": f"model_{mut_state_id}",
                                    }
                                },
                                extra_headers={"Retry-After": "2"},
                            )
                            return
                except SlotBusyError as exc:
                    self._send_json(409, {"error": str(exc), "code": "worker_busy"})
                    return
                except DaemonClosingError as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                except Exception:
                    pass

            if slot is None:
                mut_state = ctrl.mutating_state(req_model) if (req_model and hasattr(ctrl, "mutating_state")) else None
                if mut_state is not None:
                    self._send_json(
                        503,
                        {
                            "error": {
                                "message": f"Model '{req_model}' is currently {mut_state}; retry shortly.",
                                "type": "service_unavailable",
                                "code": f"model_{mut_state}",
                            }
                        },
                        extra_headers={"Retry-After": "2"},
                    )
                    return
                with ctrl.lock:
                    loaded = list(ctrl.slots)
                self._send_json(
                    503 if not loaded else 404,
                    {
                        "error": {
                            "message": (
                                "No model loaded. Run 'b70 switch <model>' or open /ui."
                                if not loaded
                                else f"Model '{req_model}' is not loaded. Loaded slots: {loaded}"
                            ),
                            "type": "service_unavailable" if not loaded else "model_not_found",
                            "code": "model_not_found",
                        }
                    },
                )
                return

            self.cors_slot = slot
            worker = slot.handle
            upstream_port = worker.plan.port
            ck_port = worker.plan.ctxkeeper_port
            active_model = worker.plan.model_id
            hang_key = (
                slot.name,
                id(worker),
                getattr(worker, "started_at", None),
                getattr(getattr(worker, "process", None), "pid", None),
            )
            conn_timeout_s, first_byte_timeout_s, stream_idle_timeout_s = _proxy_timeouts(worker.plan)
            trip_count, cooldown_s = _hang_tracker_settings()
            is_isolated, retry_after_s = hang_tracker.check_open(hang_key)
            if is_isolated:
                self._send_json(
                    503,
                    {
                        "error": {
                            "type": "upstream_timeout",
                            "code": "worker_hung",
                            "message": (
                                f"Upstream worker for slot '{slot.name}' is isolated after consecutive "
                                f"timeouts; retry in {max(1, int(math.ceil(retry_after_s)))}s."
                            ),
                        }
                    },
                    extra_headers={"Retry-After": str(max(1, int(math.ceil(retry_after_s))))},
                )
                return

            # Rewrite slot alias -> actual upstream model_id if user targeted a custom alias
            alias = req_model == slot.name or (ollama and req_model.removesuffix(":latest") == slot.name.removesuffix(":latest"))
            if model_route and body and alias and req_model != active_model:
                try:
                    obj = json.loads(body.decode("utf-8"))
                    obj["model"] = active_model
                    body = json.dumps(obj).encode("utf-8")
                except Exception:
                    pass

            via_ck = False
            if want_ck:
                if ck_port:
                    upstream_port = ck_port
                    via_ck = True
                else:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "message": f"ctxkeeper requested (+ctx), but slot '{slot.name}' was started without --ctxkeeper.",
                                "type": "invalid_request_error",
                            }
                        },
                    )
                    return

            t0 = time.perf_counter()
            first_byte_t: float | None = None
            sse_chunks = 0
            prompt_toks = 0
            comp_toks = 0
            resp_status = 502
            if track_request and ctrl.begin_request(slot) is False:
                self._send_json(409, {"error": "The requested slot changed during routing", "code": "slot_changed"})
                return

            conn = resp = upstream_sock = None
            watch_done = None
            headers_sent = False
            phase = "connect"
            try:
                conn = http.client.HTTPConnection(
                    "127.0.0.1", upstream_port, timeout=conn_timeout_s,
                )
                conn.connect()
                upstream_sock = conn.sock
                if upstream_sock is not None:
                    upstream_sock.settimeout(first_byte_timeout_s)
                phase = "first_byte"
                drop = _HOP_BY_HOP_HEADERS | {"host", "expect", "content-length", "x-b70-ctxkeeper"}
                for value in self.headers.get_all("Connection", []):
                    drop.update(name.strip().lower() for name in value.split(","))
                if expected_key is not None:
                    drop.add("authorization")
                fwd_headers = {}
                for k, v in self.headers.items():
                    if k.lower() not in drop:
                        fwd_headers[k] = v
                if body is not None:
                    fwd_headers["Content-Length"] = str(len(body))
                try:
                    conn.request(method, upstream_path or self.path, body=body, headers=fwd_headers)
                except (BrokenPipeError, ConnectionResetError):
                    # A worker can reject media before the upload completes.
                    # Read that response below, never replay the request.
                    if conn.sock is None or not (is_completion or live_audio or
                                                 (method == "POST" and path_only == "/v1/responses")):
                        raise
                live_decode = live_audio and method == "POST" and path_only.endswith(("/frames", "/commit"))
                if live_decode or (streaming and (is_completion or speech)):
                    # Capture the socket before getresponse() detaches a Connection: close response.
                    watch_done = threading.Event()
                    threading.Thread(target=_watch_stream, args=(self.connection, conn.sock, watch_done),
                                     daemon=True).start()
                resp = conn.getresponse()
                resp_status = resp.status
                if upstream_sock is not None:
                    upstream_sock.settimeout(stream_idle_timeout_s)
                phase = "stream_idle"

                self.send_response(resp.status, resp.reason)
                ct = ""
                has_cl = False
                for k, v in resp.getheaders():
                    kl = k.lower()
                    if (kl in _HOP_BY_HOP_HEADERS or kl.startswith("access-control-")
                            or (kl == "vary" and v.lower() == "origin")):
                        continue
                    if kl == "content-type":
                        ct = v.lower()
                    if kl == "content-length":
                        has_cl = True
                    if kl == "x-arcane-admission" and resp.status == 503 and v == "rejected":
                        # Upstream CORS is stripped above. Expose the forwarded
                        # rejection and retry delay under the daemon's policy.
                        self.admission_rejected = True
                    self.send_header(k, v)
                self.send_header("X-B70-Model", active_model)
                self.send_header("X-B70-Slot", slot.name)
                if via_ck:
                    self.send_header("X-B70-CtxKeeper-Active", "1")
                chunked_audio = speech and resp.chunked and not has_cl
                if chunked_audio:
                    self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True

                is_sse = "text/event-stream" in ct
                is_ndjson = "application/x-ndjson" in ct
                if is_ndjson:
                    for line in resp:
                        if first_byte_t is None and line.strip():
                            first_byte_t = time.perf_counter()
                        self.wfile.write(line)
                        self.wfile.flush()
                        if is_completion:
                            try:
                                event = json.loads(line)
                                if event.get("done"):
                                    prompt_toks = int(event.get("prompt_eval_count") or 0)
                                    comp_toks = int(event.get("eval_count") or 0)
                            except (ValueError, TypeError, AttributeError):
                                pass
                elif is_sse or not has_cl:
                    # A sized read can hide flushed events or PCM until 4 KiB or EOF.
                    read_chunk = resp.read1 if is_sse or chunked_audio else resp.read
                    marker = b"data: {"
                    tail = b""
                    while True:
                        chunk = read_chunk(16384 if chunked_audio else 4096)
                        if not chunk:
                            break
                        if first_byte_t is None and chunk.strip():
                            first_byte_t = time.perf_counter()
                        if is_completion and is_sse:
                            scan = tail + chunk
                            sse_chunks += scan.count(marker)
                            # Keep enough bytes to count a marker split across reads.
                            tail = scan[-(len(marker) - 1):]
                        if chunked_audio:
                            chunk = b"%x\r\n" % len(chunk) + chunk + b"\r\n"
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    if chunked_audio:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                else:
                    buf = bytearray()
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        if first_byte_t is None:
                            first_byte_t = time.perf_counter()
                        if is_completion and len(buf) < (4 << 20):
                            buf.extend(chunk)
                        self.wfile.write(chunk)
                    self.wfile.flush()
                    if is_completion and buf:
                        try:
                            j = json.loads(buf.decode("utf-8"))
                            usage = j.get("usage") or {}
                            prompt_toks = int(usage.get("prompt_tokens") or j.get("prompt_eval_count") or 0)
                            comp_toks = int(usage.get("completion_tokens") or j.get("eval_count") or 0)
                        except Exception:
                            pass
                hang_tracker.record_success(hang_key)
            except (TimeoutError, socket.timeout) as exc:
                _abort_socket(upstream_sock)
                if watch_done is not None and watch_done.is_set():
                    self.close_connection = True
                    resp_status = 499  # downstream closed during the upstream read
                else:
                    resp_status = 503
                    hang_tracker.record_hang(hang_key, trip_count=trip_count, cooldown_s=cooldown_s)
                    if not headers_sent:
                        self._send_json(
                            503,
                            {
                                "error": {
                                    "type": "upstream_timeout",
                                    "code": "worker_hung",
                                    "message": f"Upstream worker for slot '{slot.name}' timed out ({phase}): {exc}",
                                }
                            },
                        )
                    else:
                        self.close_connection = True
            except Exception as exc:
                if watch_done is not None and watch_done.is_set():
                    self.close_connection = True
                    resp_status = 499  # downstream closed during the upstream read
                elif isinstance(exc.__cause__, (TimeoutError, socket.timeout)):
                    _abort_socket(upstream_sock)
                    resp_status = 503
                    hang_tracker.record_hang(hang_key, trip_count=trip_count, cooldown_s=cooldown_s)
                    if not headers_sent:
                        self._send_json(
                            503,
                            {
                                "error": {
                                    "type": "upstream_timeout",
                                    "code": "worker_hung",
                                    "message": f"Upstream worker for slot '{slot.name}' timed out ({phase}): {exc.__cause__}",
                                }
                            },
                        )
                    else:
                        self.close_connection = True
                elif not headers_sent:
                    self._send_json(502, {"error": {"message": f"Upstream proxy error: {exc}", "type": "bad_gateway"}})
            finally:
                if watch_done is not None:
                    watch_done.set()
                if resp is not None:
                    resp.close()  # A Connection: close response owns its socket after getresponse().
                if conn is not None:
                    conn.close()
                if upstream_sock is not None:
                    try:
                        upstream_sock.close()
                    except OSError:
                        pass
                if track_request:
                    t1 = time.perf_counter()
                    wall_s = max(1e-6, t1 - t0)
                    ttft_ms = ((first_byte_t or t1) - t0) * 1000.0
                    eff_toks = comp_toks if comp_toks > 0 else sse_chunks
                    gen_s = max(1e-6, t1 - (first_byte_t or t0)) if sse_chunks > 1 else wall_s
                    decode_tps = (eff_toks / gen_s) if eff_toks > 0 else None
                    ctrl.finish_request(
                        model=req_model or active_model,
                        prompt_tokens=prompt_toks,
                        completion_tokens=eff_toks,
                        ttft_ms=ttft_ms if is_completion else None,
                        decode_tps=decode_tps,
                        wall_s=wall_s,
                        via_ctxkeeper=via_ck,
                        status_code=resp_status,
                        slot=slot,
                    )

        def _proxy_websocket(self) -> None:
            """Bidirectional TCP/WebSocket reverse proxy (RFC 6455 Upgrade: websocket -> 101 tunnel)."""
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            req_model = (qs.get("model", [""])[0] or "").strip()
            slot = (
                ctrl.route_slot(req_model, allow_fallback=False)
                if req_model
                else ctrl.route_slot(None)
            )
            if slot is None:
                mut_state = ctrl.mutating_state(req_model) if (req_model and hasattr(ctrl, "mutating_state")) else None
                if mut_state is not None:
                    self._send_json(
                        503,
                        {
                            "error": {
                                "message": f"Model '{req_model}' is currently {mut_state}; retry shortly.",
                                "type": "service_unavailable",
                                "code": f"model_{mut_state}",
                            }
                        },
                        extra_headers={"Retry-After": "2"},
                    )
                    return
                with ctrl.lock:
                    loaded = list(ctrl.slots)
                self._send_json(
                    503 if not loaded else 404,
                    {
                        "error": {
                            "message": (
                                "No model loaded. Run 'b70 switch <model>' or open /ui."
                                if not loaded
                                else f"Model '{req_model}' is not loaded. Loaded slots: {loaded}"
                            ),
                            "type": "service_unavailable" if not loaded else "model_not_found",
                            "code": "model_not_found",
                        }
                    },
                )
                return

            self.cors_slot = slot
            if ctrl.begin_request(slot) is False:
                self._send_json(409, {"error": "The requested slot changed during routing", "code": "slot_changed"})
                return

            upstream: socket.socket | None = None
            try:
                base = urlsplit(slot.handle.base_url())
                upstream_host = base.hostname or "127.0.0.1"
                upstream_port = base.port or slot.handle.plan.port
                hs_deadline = time.monotonic() + _WS_HANDSHAKE_TIMEOUT_S

                def _hs_remaining() -> float:
                    return hs_deadline - time.monotonic()

                rem = _hs_remaining()
                if ctrl.closing.is_set() or rem <= 0.0:
                    self._send_json(503, {"error": {"message": "Daemon is shutting down", "type": "service_unavailable"}})
                    return
                try:
                    upstream = socket.create_connection((upstream_host, upstream_port), timeout=rem)
                except OSError as exc:
                    self._send_json(502, {"error": {"message": f"WebSocket upstream unavailable: {exc}", "type": "bad_gateway"}})
                    return

                # Forward exact path + query string and WebSocket upgrade headers verbatim.
                drop = {"host", "proxy-connection", "keep-alive"}
                if expected_key is not None:
                    drop.add("authorization")
                req_lines = [
                    f"GET {self.path} HTTP/1.1",
                    f"Host: {upstream_host}:{upstream_port}",
                ]
                has_upgrade = False
                has_connection = False
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in drop:
                        continue
                    if kl == "upgrade":
                        has_upgrade = True
                    elif kl == "connection":
                        has_connection = True
                    req_lines.append(f"{k}: {v}")
                if not has_upgrade:
                    req_lines.append("Upgrade: websocket")
                if not has_connection:
                    req_lines.append("Connection: Upgrade")
                req_raw = ("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1", errors="ignore")
                rem = _hs_remaining()
                if ctrl.closing.is_set() or rem <= 0.0:
                    self._send_json(504, {"error": {"message": "WebSocket upstream handshake timed out", "type": "gateway_timeout"}})
                    return
                upstream.settimeout(rem)
                try:
                    upstream.sendall(req_raw)
                except OSError as exc:
                    self._send_json(502, {"error": {"message": f"WebSocket upstream write failed: {exc}", "type": "bad_gateway"}})
                    return

                # Read upstream HTTP upgrade response headers (bounded at 64 KiB and total handshake deadline).
                resp_buf = bytearray()
                while b"\r\n\r\n" not in resp_buf:
                    if ctrl.closing.is_set():
                        return
                    rem = _hs_remaining()
                    if rem <= 0.0:
                        self._send_json(504, {"error": {"message": "WebSocket upstream handshake timed out", "type": "gateway_timeout"}})
                        return
                    if len(resp_buf) >= 65536:
                        self._send_json(502, {"error": {"message": "WebSocket upstream response header too large", "type": "bad_gateway"}})
                        return
                    upstream.settimeout(min(rem, _WS_SELECT_POLL_S))
                    try:
                        chunk = upstream.recv(4096)
                    except socket.timeout:
                        continue
                    except OSError as exc:
                        self._send_json(502, {"error": {"message": f"WebSocket upstream handshake failed: {exc}", "type": "bad_gateway"}})
                        return
                    if not chunk:
                        self._send_json(502, {"error": {"message": "WebSocket upstream closed before handshake", "type": "bad_gateway"}})
                        return
                    resp_buf.extend(chunk)

                hdr_bytes, sep, leftover = bytes(resp_buf).partition(b"\r\n\r\n")
                status_line = hdr_bytes.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
                parts = status_line.split(" ", 2)
                status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 502

                self.close_connection = True
                client_sock = self.connection

                if status_code != 101:
                    # Non-101 response (e.g. 400/401/404/503): relay headers + bounded body with explicit deadline.
                    relay_deadline = time.monotonic() + _WS_NON101_RELAY_TIMEOUT_S
                    try:
                        client_sock.settimeout(_WS_NON101_RELAY_TIMEOUT_S)
                        client_sock.sendall(hdr_bytes + sep)
                        if leftover:
                            client_sock.sendall(leftover)
                    except OSError:
                        return
                    while not ctrl.closing.is_set():
                        rem = relay_deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        upstream.settimeout(min(rem, _WS_SELECT_POLL_S))
                        try:
                            chunk = upstream.recv(16384)
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                        if not chunk:
                            break
                        try:
                            client_sock.settimeout(max(0.05, relay_deadline - time.monotonic()))
                            client_sock.sendall(chunk)
                        except OSError:
                            break
                    return

                # 101 Switching Protocols: queue 101 headers + any trailing bytes into the nonblocking bounded tunnel.
                _tunnel_websocket(
                    client_sock,
                    upstream,
                    ctrl.closing,
                    initial_to_client=hdr_bytes + sep + leftover,
                )
            finally:
                if upstream is not None:
                    try:
                        upstream.close()
                    except OSError:
                        pass
                with ctrl.lock:
                    slot.in_flight = max(0, slot.in_flight - 1)
                with ctrl.metrics_lock:
                    ctrl.requests_active = max(0, ctrl.requests_active - 1)

        def do_GET(self) -> None:
            if self.headers.get("Upgrade", "").strip().lower() == "websocket":
                self._proxy_websocket()
                return
            parsed = urlsplit(self.path)
            path_only = parsed.path
            qs = parse_qs(parsed.query)
            if path_only in ("/ui", "/ui/"):
                self._send_html(200, DASHBOARD_HTML)
                return
            if path_only == "/admin/status":
                self._send_json(200, ctrl.status())
                return
            if path_only == "/admin/stats":
                if qs.get("stream", [""])[0] == "1":
                    self._stream_stats_sse()
                else:
                    self._send_json(200, ctrl.live_stats())
                return
            if path_only == "/admin/catalog":
                entries = [entry_to_dict(e) for e in discover_models()]
                self._send_json(200, {"models": entries})
                return
            if path_only == "/v1/models":
                self._send_json(200, ctrl.openai_models_list())
                return
            if path_only == "/v1/fit":
                try:
                    fit_kwargs: dict[str, Any] = {}
                    for param in ("model", "model_gb", "vram_mb", "vmm_reserved_va_mb", "hpc_budget_mb", "slots", "ctx", "kv", "mode", "quality", "ple_vram", "ple_mb"):
                        vals = qs.get(param)
                        if vals and vals[0] != "":
                            fit_kwargs[param] = vals[0]
                    self._send_json(200, evaluate_hardware_fit(**fit_kwargs))
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": {"type": "not_found", "message": str(exc)}})
                except ValueError as exc:
                    self._send_json(400, {"error": {"type": "invalid_request_error", "message": str(exc)}})
                return
            if path_only == "/api/version":
                self._send_json(200, {"version": "0.5.0-arcane"})
                return
            if path_only == "/api/tags":
                try:
                    self._send_json(200, ctrl.ollama_tags())
                except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
                    self._send_json(502, {"error": f"Could not read worker /api/tags: {exc}"})
                return
            if path_only == "/health":
                model_vals = qs.get("model")
                if model_vals is not None:
                    model = model_vals[0]
                    # Mirror the +ctx aliases from /v1/models. Health always comes
                    # from the underlying worker, even when chat uses ctxkeeper.
                    slot = ctrl.route_slot(model.removesuffix("+ctx"), allow_fallback=False)
                    if slot is None or (model.endswith("+ctx") and not slot.handle.plan.ctxkeeper_port):
                        self._send_json(404, {"error": "No matching loaded slot", "code": "model_not_found"})
                    else:
                        self._proxy("GET", slot_override=slot, upstream_path="/health")
                    return
                st = ctrl.status()
                if st["active"]:
                    self._proxy("GET", upstream_path="/health")
                else:
                    self._send_json(200, {"status": "idle", "daemon": st["daemon"], "slots": [],
                                          "max_concurrent_generations": 0,
                                          "audio_transcription": False, "audio_live_input": False,
                                          "features": {"audio_transcription": False, "audio_live_input": False},
                                          "client_capabilities": {"chat": False, "tts": False,
                                                                  "audio_transcriptions": False,
                                                                  "audio_live_input": False}})
                return
            self._proxy("GET")

        def do_POST(self) -> None:
            path_only = urlsplit(self.path).path
            is_admin = _is_admin_mutation(path_only)
            if is_admin and not self._check_admin_origin():
                return
            body = self._read_body()
            if body is None:
                return
            if is_admin and not self._check_admin_content_type():
                return
            if path_only in ("/admin/models/load", "/v1/admin/load", "/admin/load"):
                try:
                    payload = json.loads(body.decode("utf-8") or "{}")
                    res = ctrl.load_model(payload)
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except SlotBusyError as exc:
                    self._send_json(409, {"error": str(exc)})
                except DaemonClosingError as exc:
                    self._send_json(503, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if path_only == "/admin/models/unload":
                try:
                    payload = json.loads(body.decode("utf-8") or "{}")
                    res = ctrl.unload_model(
                        slot=payload.get("slot") or payload.get("model"),
                        unload_all=_payload_bool(payload.get("all"), "all"),
                    )
                    self._send_json(200, res)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if path_only == "/admin/models/pull":
                try:
                    payload = json.loads(body.decode("utf-8") or "{}")
                    entry = resolve_model(str(payload.get("model") or ""))
                    raw_ple = payload.get("ple")
                    ple = validate_ple(entry, raw_ple) if raw_ple is not None else None
                    extra = {"ple_override": ple} if ple is not None else {}
                    pull_model(
                        entry,
                        include_drafter=bool(payload.get("include_drafter", True)),
                        include_vision=bool(payload.get("include_vision", False)),
                        include_lora=_payload_bool(payload.get("include_lora", True), "include_lora"),
                        **extra,
                    )
                    self._send_json(200, {"status": "pulled", "model": entry_to_dict(entry)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            self._proxy("POST", body=body)

        def do_DELETE(self) -> None:
            self._proxy("DELETE")

    return Handler


def daemon_api_key(api_key: str | None = None) -> str:
    return (api_key or "").strip() or os.environ.get("B70_API_KEY", "").strip()


def daemon_bind_allowed(host: str, api_key: str, allow_unauthenticated: bool) -> bool:
    if host in {"127.0.0.1", "localhost", "::1"} or api_key or allow_unauthenticated:
        return True
    print(f"b70d: binding to {host!r} requires --api-key or B70_API_KEY. "
          "Use --allow-unauthenticated to explicitly allow access without a key.", file=sys.stderr)
    return False


class ThreadingHTTPServer(_ThreadingHTTPServer):
    request_queue_size = 256


class _IPv6HTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def run_daemon(
    host: str = "127.0.0.1",
    port: int = 8001,
    initial_load: dict[str, Any] | None = None,
    auto_switch: bool = False,
    api_key: str | None = None,
    allow_unauthenticated: bool = False,
    max_in_flight: int = 0,
) -> int:
    key = daemon_api_key(api_key)
    if not daemon_bind_allowed(host, key, allow_unauthenticated):
        return 2
    ctrl = DaemonController(host=host, port=port, auto_switch=auto_switch, max_in_flight=max_in_flight)
    server_type = _IPv6HTTPServer if ":" in host else ThreadingHTTPServer
    server = server_type((host, port), make_handler(ctrl, key))
    server.daemon_threads = True

    def _sig_handler(signum, _frame):
        if ctrl.closing.is_set():
            return
        ctrl.closing.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    state = None
    stop_file = None
    try:
        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)
        if port == 0:
            ctrl.port = port = server.server_port
        state = {"pid": os.getpid(), "host": host, "port": port, "started_at": time.time(),
                 "start_ticks": process_start_ticks(os.getpid())}
        if WINDOWS:
            # Windows SIGTERM would bypass the cleanup in finally.
            if hasattr(signal, "SIGBREAK"):
                signal.signal(signal.SIGBREAK, _sig_handler)
            stop_file = windows_stop_path(state["pid"], state["start_ticks"])

            def watch_stop():
                while not ctrl.closing.wait(0.2):
                    if stop_file.is_file():
                        _sig_handler(None, None)
                        return

            threading.Thread(target=watch_stop, daemon=True).start()
        _write_daemon_state(state)
        if initial_load:
            ctrl.load_model(initial_load)
        print(
            f"[b70d] Listening on http://{host}:{port}  "
            f"(Dashboard: /ui | OpenAI: /v1/* | Stats: /admin/stats)",
            file=sys.stderr,
            flush=True,
        )
        server.serve_forever(poll_interval=0.5)
    except DaemonClosingError:
        # SIGTERM can arrive while resolving or starting the initial model.
        pass
    finally:
        try:
            ctrl.shutdown()
        finally:
            server.server_close()
            if state is not None:
                remove_daemon_state(state)
            if stop_file is not None:
                stop_file.unlink(missing_ok=True)
    return 0
