"""Local HTTP control daemon (b70d): OpenAI /v1/* streaming proxy + /admin/* live model switching."""
from __future__ import annotations

import http.client
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .catalog import discover_models, entry_to_dict, resolve_model
from .downloader import pull_model
from .hardware import get_b70_home, report_to_dict, run_doctor
from .planner import (
    LaunchOptions,
    WorkerHandle,
    build_launch_plan,
    parse_ctx_size,
    pick_free_port,
    start_worker,
    stop_worker,
)


def daemon_state_path() -> Path:
    d = get_b70_home() / "run"
    d.mkdir(parents=True, exist_ok=True)
    return d / "daemon.json"


class DaemonController:
    """Thread-safe controller owning one active engine worker + live model switching."""

    def __init__(self, host: str, port: int, auto_switch: bool = False):
        self.host = host
        self.port = port
        self.auto_switch = auto_switch
        self.lock = threading.RLock()
        self.worker: WorkerHandle | None = None
        self.started_at = time.time()

    def status(self) -> dict[str, Any]:
        with self.lock:
            w = self.worker
            active = None
            if w is not None and w.alive:
                active = {
                    "model": w.plan.model_id,
                    "model_path": w.plan.model_path,
                    "backend": w.plan.backend,
                    "tier": w.plan.tier,
                    "quality": w.plan.effective_quality,
                    "requested_quality": w.plan.requested_quality,
                    "fidelity_badge": w.plan.fidelity_badge,
                    "quality_warning": w.plan.quality_warning,
                    "profile": w.plan.profile,
                    "cards": w.plan.cards,
                    "topology": w.plan.topology_label,
                    "ctx": w.plan.ctx,
                    "concurrency": w.plan.concurrency,
                    "upstream_url": w.base_url(),
                    "ctxkeeper_url": w.ctxkeeper_url(),
                    "pid": w.process.pid,
                    "log_path": str(w.log_path),
                    "uptime_s": round(time.time() - w.started_at, 1),
                }
            elif w is not None and not w.alive:
                self.worker = None

        doc = report_to_dict(run_doctor())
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
            "hardware": {
                "b70_count": doc["b70_count"],
                "free_b70_cards": doc["free_b70_cards"],
                "gpus": doc["gpus"],
                "sycl_ok": doc["sycl_runtime"]["ok"],
            },
        }

    def load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_query = str(payload.get("model") or "").strip()
        if not model_query:
            raise ValueError("Missing 'model' field")

        entry = resolve_model(model_query)
        if not entry.local_path:
            raise FileNotFoundError(
                f"Model '{entry.id}' is not installed locally. Run 'b70 pull {entry.id}' first."
            )

        upstream_port = pick_free_port("127.0.0.1")
        cards_raw = payload.get("cards")
        cards = [int(c) for c in cards_raw] if cards_raw else None
        gpus_raw = payload.get("gpus")
        gpus = int(gpus_raw) if gpus_raw is not None else None
        ctx = parse_ctx_size(payload.get("ctx"))
        ctx_per_sess = parse_ctx_size(payload.get("ctx_per_session")) or 8192

        opts = LaunchOptions(
            quality=str(payload.get("quality") or "lossless"),
            strict_quality=bool(payload.get("strict_quality", False)),
            profile=str(payload.get("profile") or "single"),
            gpus=gpus,
            cards=cards,
            ctx=ctx,
            concurrency=int(payload.get("concurrency") or 32),
            ctx_per_session=ctx_per_sess,
            host="127.0.0.1",
            port=upstream_port,
            use_drafter=bool(payload.get("use_drafter", True)),
            use_vision=bool(payload.get("use_vision", False)),
            ctxkeeper=bool(payload.get("ctxkeeper", False)),
            ctxkeeper_port=(
                int(payload["ctxkeeper_port"])
                if payload.get("ctxkeeper_port")
                else (self.port + 100 if payload.get("ctxkeeper") else None)
            ),
            ctxkeeper_budget=int(payload.get("ctxkeeper_budget") or 24576),
            ctxkeeper_recipe=str(payload.get("ctxkeeper_recipe") or "agent"),
        )

        with self.lock:
            # Unload previous worker first so GPUs and card locks are cleanly released
            if self.worker is not None:
                stop_worker(self.worker)
                self.worker = None
                time.sleep(0.3)

            plan = build_launch_plan(entry, opts)
            if plan.quality_warning:
                print(f"[b70d] WARNING: {plan.quality_warning}", file=sys.stderr, flush=True)
            print(
                f"[b70d] Loading {plan.model_id} via {plan.backend} ({plan.topology_label}) "
                f"[{plan.fidelity_badge}]...",
                file=sys.stderr,
                flush=True,
            )
            handle = start_worker(plan, wait_ready_s=float(payload.get("timeout_s") or 300.0))
            self.worker = handle
            print(
                f"[b70d] Ready: {plan.model_id} on upstream {handle.base_url()}"
                + (f" (ctxkeeper: {handle.ctxkeeper_url()})" if handle.ctxkeeper_url() else ""),
                file=sys.stderr,
                flush=True,
            )
        return self.status()

    def unload_model(self) -> dict[str, Any]:
        with self.lock:
            if self.worker is not None:
                print(f"[b70d] Unloading {self.worker.plan.model_id}...", file=sys.stderr, flush=True)
                stop_worker(self.worker)
                self.worker = None
        return self.status()

    def shutdown(self) -> None:
        self.unload_model()


def make_handler(ctrl: DaemonController):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            # Keep stderr clean except for lifecycle events
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length > 0 else b""

        def _proxy(self, method: str, body: bytes | None = None) -> None:
            # Optional auto-switch on /v1/chat/completions or /v1/completions
            if (
                method == "POST"
                and body
                and self.path.startswith("/v1/")
                and ctrl.auto_switch
            ):
                try:
                    req_json = json.loads(body.decode("utf-8"))
                    req_model = req_json.get("model")
                    if req_model:
                        req_base = str(req_model).removesuffix("-chat")
                        with ctrl.lock:
                            cur = ctrl.worker.plan.model_id if (ctrl.worker and ctrl.worker.alive) else None
                        if cur is None or (req_base != cur and req_model != cur):
                            try:
                                entry = resolve_model(req_base)
                                if entry.local_path and entry.id != cur:
                                    ctrl.load_model({"model": entry.id})
                            except Exception:
                                pass
                except Exception:
                    pass

            with ctrl.lock:
                worker = ctrl.worker
                if worker is None or not worker.alive:
                    self._send_json(
                        503,
                        {
                            "error": {
                                "message": "No model loaded. Run 'b70 switch <model>' or POST /admin/models/load.",
                                "type": "service_unavailable",
                            }
                        },
                    )
                    return
                upstream_port = worker.plan.port
                active_model = worker.plan.model_id

            conn = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=600)
            try:
                fwd_headers = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("host", "connection", "transfer-encoding", "content-length"):
                        continue
                    fwd_headers[k] = v
                if body is not None:
                    fwd_headers["Content-Length"] = str(len(body))
                conn.request(method, self.path, body=body, headers=fwd_headers)
                resp = conn.getresponse()

                self.send_response(resp.status, resp.reason)
                hop = {"connection", "keep-alive", "transfer-encoding", "proxy-authenticate", "proxy-authorization", "te", "trailers", "upgrade"}
                ct = ""
                has_cl = False
                for k, v in resp.getheaders():
                    kl = k.lower()
                    if kl in hop:
                        continue
                    if kl == "content-type":
                        ct = v.lower()
                    if kl == "content-length":
                        has_cl = True
                    self.send_header(k, v)
                self.send_header("X-B70-Model", active_model)
                self.send_header("Connection", "close")
                self.end_headers()

                # Stream SSE or large bodies chunk-by-chunk
                if "text/event-stream" in ct or not has_cl:
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                    self.wfile.flush()
            except Exception as exc:
                self._send_json(502, {"error": {"message": f"Upstream proxy error: {exc}", "type": "bad_gateway"}})
            finally:
                conn.close()

        def do_GET(self) -> None:
            if self.path == "/admin/status":
                self._send_json(200, ctrl.status())
                return
            if self.path == "/admin/catalog":
                entries = [entry_to_dict(e) for e in discover_models()]
                self._send_json(200, {"models": entries})
                return
            if self.path == "/health":
                st = ctrl.status()
                if st["active"]:
                    self._proxy("GET")
                else:
                    self._send_json(200, {"status": "idle", "daemon": st["daemon"], "active": None})
                return
            self._proxy("GET")

        def do_POST(self) -> None:
            body = self._read_body()
            if self.path == "/admin/models/load":
                try:
                    payload = json.loads(body.decode("utf-8") or "{}")
                    res = ctrl.load_model(payload)
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if self.path == "/admin/models/unload":
                self._send_json(200, ctrl.unload_model())
                return
            if self.path == "/admin/models/pull":
                try:
                    payload = json.loads(body.decode("utf-8") or "{}")
                    entry = resolve_model(str(payload.get("model") or ""))
                    pull_model(
                        entry,
                        include_drafter=bool(payload.get("include_drafter", True)),
                        include_vision=bool(payload.get("include_vision", False)),
                    )
                    self._send_json(200, {"status": "pulled", "model": entry_to_dict(entry)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            self._proxy("POST", body=body)

        def do_DELETE(self) -> None:
            self._proxy("DELETE")

    return Handler


def run_daemon(
    host: str = "127.0.0.1",
    port: int = 8001,
    initial_load: dict[str, Any] | None = None,
    auto_switch: bool = False,
) -> int:
    ctrl = DaemonController(host=host, port=port, auto_switch=auto_switch)
    server = ThreadingHTTPServer((host, port), make_handler(ctrl))
    server.daemon_threads = True

    state_file = daemon_state_path()
    state_file.write_text(
        json.dumps({"pid": os.getpid(), "host": host, "port": port, "started_at": time.time()}, indent=2) + "\n",
        encoding="utf-8",
    )

    stopping = threading.Event()

    def _sig_handler(signum, _frame):
        if stopping.is_set():
            return
        stopping.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        if initial_load:
            ctrl.load_model(initial_load)
        print(
            f"[b70d] Listening on http://{host}:{port}  "
            f"(OpenAI: /v1/chat/completions | Admin: /admin/status, /admin/models/load)",
            file=sys.stderr,
            flush=True,
        )
        server.serve_forever(poll_interval=0.5)
    finally:
        ctrl.shutdown()
        server.server_close()
        state_file.unlink(missing_ok=True)
    return 0
