"""Dashboard, worker selection and launch controls through b70d's public routes."""
import contextlib
import http.client
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from b70_cli import catalog, daemon, planner
from test_b70_daemon_stream import serve


def request(port, method, path, payload=None, headers=None):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
        conn.request(method, path, json.dumps(payload) if payload is not None else None,
                     {"Content-Type": "application/json", **(headers or {})})
        with conn.getresponse() as resp:
            raw = resp.read()
            data = json.loads(raw) if raw and resp.headers.get_content_type() == "application/json" else raw
            return resp.status, resp.headers, data


class Controls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = {}
        self.external = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.elements[attrs["id"]] = tag, attrs
        if tag in ("script", "link") and ("src" in attrs or "href" in attrs):
            self.external.append(attrs)


class DashboardTests(unittest.TestCase):
    def test_dashboard_http_contains_launch_controls_and_gated_sampling_fields(self):
        with serve(daemon.make_handler(mock.Mock())) as port:
            status, headers, raw = request(port, "GET", "/ui")
        self.assertEqual((status, headers.get_content_type()), (200, "text/html"))
        html = raw.decode()
        controls = Controls()
        controls.feed(html)
        self.assertFalse(controls.external)
        for field in ("drafter", "dflash", "dflash_spec", "mtp", "mtp_weights", "ctx", "slots", "kv",
                      "p2p", "tool_dialect", "host_cache_mb", "ctxkeeper_budget", "ctxkeeper_recipe", "ctxk"):
            with self.subTest(field=field):
                self.assertIn("f-" + field, controls.elements)
        self.assertIn("c-plusctx", controls.elements)
        fieldset, attrs = controls.elements["sampling-controls"]
        self.assertEqual(fieldset, "fieldset")
        self.assertIn("disabled", attrs)
        for name in ("temperature", "top_p", "min_p", "repetition_penalty", "seed"):
            tag, attrs = controls.elements["c-" + name]
            self.assertEqual((tag, attrs["name"], attrs["type"]), ("input", name, "number"))
        self.assertIn("engine-capabilities", controls.elements)
        self.assertIn("sampling=0", html)
        self.assertIn("caps.sampling === true", html)
        for key in ("sampling", "vision", "host_cache", "g2", "tool_dialect", "ctx", "slots", "kv", "mode", "p2p"):
            self.assertIn("caps." + key, html)

    def test_idle_discovery_and_authenticated_ollama_cors(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        with serve(daemon.make_handler(ctrl, "fixture-key")) as port:
            auth = {"Authorization": "Bearer fixture-key"}
            for method, path, payload in (("GET", "/api/version", None), ("GET", "/api/tags", None),
                                          ("POST", "/api/chat", {})):
                status, headers, _ = request(port, "OPTIONS", path)
                self.assertEqual(status, 204)
                self.assertEqual(headers.get_all("Access-Control-Allow-Origin"), ["*"])
                status, headers, _ = request(port, method, path, payload)
                self.assertEqual(status, 401)
                self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
            self.assertEqual(request(port, "GET", "/api/version", headers=auth)[2], {"version": "0.5.0-arcane"})
            self.assertEqual(request(port, "GET", "/api/tags", headers=auth)[2], {"models": []})

    def test_model_selection_for_health_tags_show_and_streaming_chat(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        release = threading.Event()
        seen = []
        chat = {"model": "secondary", "messages": [{"role": "user", "content": "clock"}],
                "options": {"temperature": .5, "seed": 0}}

        def worker(model, sampling):
            class Upstream(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def reply(self, obj):
                    raw = json.dumps(obj).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(raw)

                def do_GET(self):
                    if self.path == "/api/tags":
                        self.reply({"models": [{"model": model, "name": model, "size": 0, "digest": "",
                                                "details": {"family": "llama", "format": "gguf"}}]})
                    elif self.path == "/health":
                        self.reply({"status": "ready", "capabilities": {"sampling": sampling}})
                    else:
                        self.send_error(404)

                def do_POST(self):
                    payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    seen.append((self.path, model, payload))
                    if self.path == "/api/show":
                        self.reply({"capabilities": ["completion"]})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(b'{"done":false,"message":{"content":"x"}}\n')
                    self.wfile.flush()
                    release.wait(4)
                    self.wfile.write(b'{"done":true,"prompt_eval_count":3,"eval_count":1}\n')

            return Upstream

        with contextlib.ExitStack() as stack:
            for alias, model, sampling in (("primary", "one", False), ("secondary", "two", True)):
                upstream = stack.enter_context(serve(worker(model, sampling)))
                handle = mock.Mock()
                handle.plan.model_id, handle.plan.port = model, upstream
                handle.plan.ctxkeeper_port, handle.plan.backend = None, "b70-universal"
                handle.alive = True
                ctrl.slots[alias] = daemon.ManagedSlot(alias, handle)
            ctrl.primary_slot = "primary"
            stack.enter_context(mock.patch.object(ctrl, "status", return_value={"active": {"slot": "primary"}}))
            port = stack.enter_context(serve(daemon.make_handler(ctrl)))
            status, _, health = request(port, "GET", "/health?model=secondary")
            self.assertEqual((status, health["capabilities"]["sampling"]), (200, True))
            status, _, tags = request(port, "GET", "/api/tags")
            self.assertEqual(status, 200, tags)
            self.assertEqual({tag["name"] for tag in tags["models"]}, {"one", "two", "primary", "secondary"})
            self.assertEqual(request(port, "POST", "/api/show", {"model": "secondary"})[0], 200)
            conn = stack.enter_context(contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)))
            conn.request("POST", "/api/chat", json.dumps(chat))
            with conn.getresponse() as resp:
                try:
                    self.assertEqual(resp.headers.get_all("Access-Control-Allow-Origin"), ["*"])
                    self.assertFalse(json.loads(resp.readline())["done"])
                    self.assertEqual(ctrl.slots["secondary"].in_flight, 1)
                finally:
                    release.set()
                self.assertTrue(json.loads(resp.read())["done"])
            self.assertEqual(seen, [("/api/show", "two", {"model": "two"}),
                                    ("/api/chat", "two", {**chat, "model": "two"})])


class LaunchControlTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        bundle = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(bundle)}))
        self.weights = bundle / "fixture.safetensors"
        self.weights.touch()
        self.drafter = bundle / "dflash"
        self.drafter.mkdir()
        model = bundle / "fixture.gguf"
        model.touch()
        script = bundle / "serve" / "universal_server.py"
        script.parent.mkdir()
        flags = ("--tool-dialect", "--mtp-weights", "--dflash", "--dflash-spec", "--p2p", "--mode")
        script.write_text("\n".join(f"ap.add_argument('{flag}')" for flag in flags))
        entry = catalog.ModelEntry(id="fixture", name="Fixture", tier=1, engine="b70-universal",
                                   architecture="qwen4exp", local_path=str(model))
        self.ctrl = daemon.DaemonController("127.0.0.1", 8001)
        stack.enter_context(mock.patch.object(daemon, "resolve_model", return_value=entry))
        stack.enter_context(mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle))
        stack.enter_context(mock.patch.object(planner, "find_ctxkeeper", return_value="ctxkeeper.py"))
        stack.enter_context(mock.patch.object(planner, "build_sycl_env", return_value={}))
        stack.enter_context(mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[0])))
        stack.enter_context(mock.patch.object(self.ctrl, "status", return_value={"status": "ok"}))
        self.stop = stack.enter_context(mock.patch.object(daemon, "stop_worker"))
        self.start = stack.enter_context(mock.patch.object(daemon, "start_worker"))
        self.port = stack.enter_context(serve(daemon.make_handler(self.ctrl)))

    def load(self, **settings):
        return request(self.port, "POST", "/admin/models/load", {"model": "fixture", **settings})

    def test_dashboard_settings_reach_worker_and_ctxkeeper(self):
        status, _, result = self.load(keep_existing=True, use_drafter=True, mtp=3, mtp_weights=str(self.weights),
                                      kv="q8_0", ctx=4096, slots=2, p2p="off", tool_dialect="generic_json",
                                      host_cache_mb=0, ctxkeeper=True, ctxkeeper_budget=1024, ctxkeeper_recipe="qwen")
        self.assertEqual(status, 200, result)
        plan = self.start.call_args.args[0]
        for flag, value in (("--ctx", "4096"), ("--slots", "2"), ("--mtp", "3"),
                            ("--mtp-weights", str(self.weights)), ("--kv", "q8"), ("--p2p", "off"),
                            ("--tool-dialect", "generic_json")):
            self.assertEqual(plan.command[plan.command.index(flag) + 1], value)
        self.assertEqual(plan.effective_quality, "balanced")
        self.assertEqual(plan.env["B70_HOST_CACHE_MB"], "0")
        for flag, value in (("--budget", "1024"), ("--recipe", "qwen")):
            self.assertEqual(plan.ctxkeeper_command[plan.ctxkeeper_command.index(flag) + 1], value)

    def test_dflash_and_f16_reach_worker(self):
        status, _, result = self.load(keep_existing=True, kv="f16", dflash=str(self.drafter),
                                      dflash_spec=4, host_cache_mb=128)
        self.assertEqual(status, 200, result)
        plan = self.start.call_args.args[0]
        for flag, value in (("--dflash", str(self.drafter)), ("--dflash-spec", "4"), ("--kv", "f16")):
            self.assertEqual(plan.command[plan.command.index(flag) + 1], value)
        self.assertEqual(plan.env["B70_HOST_CACHE_MB"], "128")

    def test_busy_switch_and_invalid_controls_preserve_loaded_worker(self):
        handle = mock.Mock()
        handle.alive, handle.plan.cards = True, [0]
        current = daemon.ManagedSlot("fixture", handle, 1)
        self.ctrl.slots["fixture"] = current
        self.ctrl.primary_slot = "fixture"
        self.assertEqual(self.load(ctx=512)[0], 409)
        self.assertEqual(self.load(keep_existing=True, ctx=512)[0], 409)
        current.in_flight = 0
        for fields in ({"host_cache_mb": -1}, {"kv": "unknown"},
                       {"kv": "q8_0", "quality": "lossless"},
                       {"dflash": str(self.drafter), "mtp": 2}):
            with self.subTest(settings=fields):
                self.assertEqual(self.load(**fields)[0], 400)
                self.assertIs(self.ctrl.slots["fixture"], current)
        self.stop.assert_not_called()
        self.start.assert_not_called()
