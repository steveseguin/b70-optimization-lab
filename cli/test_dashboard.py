"""Dashboard, worker selection and launch controls through b70d's public routes."""
import contextlib
import http.client
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from b70_cli import catalog, daemon, planner
from b70_cli.dashboard import DASHBOARD_HTML
from test_b70 import _free_b70_report
from test_b70_daemon_stream import serve


def request(port, method, path, payload=None, headers=None):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
        body = payload if payload is None or isinstance(payload, bytes) else json.dumps(payload)
        conn.request(method, path, body,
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


@unittest.skipUnless(shutil.which("node"), "SKIPPED: Node.js is needed to exercise the dashboard JavaScript")
class DashboardScriptCase(unittest.TestCase):
    def run_dashboard(self, test):
        """Exercise the actual form listeners with a small DOM stub and no network."""
        script = DASHBOARD_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
        controls = Controls()
        controls.feed(DASHBOARD_HTML)
        setup = """
            import assert from 'node:assert/strict';
            const markup = """ + json.dumps(controls.elements, ensure_ascii=False) + """;
            const location = {origin:'http://127.0.0.1:8765'};
            const fields = {};
            const defaults = {'c-response-format':'text', 'c-schema-preset':'entity_extraction', 'export-format':'curl'};
            function node(tag, attrs = {}) {
              return {
                tag, name:attrs.name, value:attrs.value ?? defaults[attrs.id] ?? '', textContent:'',
                disabled:'disabled' in attrs, hidden:'hidden' in attrs, children:[],
                get valueAsNumber() { return Number(this.value); },
                get lastElementChild() { return this.children.at(-1); },
                get childElementCount() { return this.children.length; },
                append(...items) {
                  for (const item of items) {
                    if (typeof item === 'string') this.textContent += item;
                    else { item.parentElement = this; this.children.push(item); }
                  }
                },
                prepend(item) { item.parentElement = this; this.children.unshift(item); },
                remove() { this.parentElement.children.splice(this.parentElement.children.indexOf(this), 1); },
                replaceChildren(...items) { this.children = []; this.append(...items); },
                querySelectorAll:() => [],
                setCustomValidity(error) { this.validationMessage = error; },
                setAttribute(name, value) { this[name] = value; },
                checkValidity() { return !this.validationMessage; },
                showModal() { this.open = true; },
                close() { this.open = false; this.onclose?.(); },
                requestSubmit() { return this.submit({preventDefault() {}}); },
                contains(target) { return target === fields['c-prompt']; },
                addEventListener(type, callback) { this[type === 'close' ? 'onclose' : type] = callback; },
              };
            }
            const document = {
                getElementById(id) {
                  assert.ok(markup[id], 'Missing dashboard element: ' + id);
                  return fields[id] ??= node(...markup[id]);
                },
                createElement:node,
                addEventListener(type, callback) { this[type] = callback; },
            };
            class EventSource {}
            let fetch = async () => ({json:() => ({})}); // initial catalog
            const submit = id => document.getElementById(id).submit({preventDefault() {}});
        """
        result = subprocess.run(["node", "--input-type=module", "-"], input=setup + script + test,
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout


class DashboardScriptTests(DashboardScriptCase):
    def test_malformed_cards_block_the_entire_load(self):
        self.run_dashboard("""
            const loads = [];
            fetch = async (url, options) => {
              loads.push(JSON.parse(options.body));
              return {ok:true, json:() => ({})};
            };
            for (const value of ['x', '0,x', '0,1x', '1.5', '-1', '1e2', '1,,2', ',1', '1,', '0,00', '9007199254740993']) {
              $('f-cards').value = value;
              $('load-status').textContent = '';
              await submit('launch-form');
              assert.match($('load-status').textContent, /invalid.*card/i, value);
              assert.equal(loads.length, 0, value);
              assert.equal($('btn-load').disabled, false);
            }
            $('f-cards').value = ' 2, 0 ';
            await submit('launch-form');
            assert.deepEqual(loads[0].cards, [2, 0]);
            $('f-cards').value = ' ';
            await submit('launch-form');
            assert.equal('cards' in loads[1], false);
        """)

    def test_reasoning_and_content_in_one_delta_are_both_rendered(self):
        self.run_dashboard(r"""
            $('c-model').value = 'fixture';
            const deltas = [{reasoning_content:'a'}, {reasoning_content:'b', content:'c'}, {content:'d'}];
            const events = deltas.map(delta => 'data: ' + JSON.stringify({choices:[{delta}]}) + '\n\n');
            fetch = async () => new Response(events.join('') + 'data: [DONE]\n\n');
            await submit('chat-form');
            assert.equal($('chat-out').textContent, 'abcd');
            assert.match($('chat-status').textContent, /^Done: 3 chunks/);
        """)

    def test_superseded_chat_cannot_write_or_unlock_the_latest_chat(self):
        self.run_dashboard(r"""
            const streams = [];
            // Deliberately allow queued data to arrive after abort.
            fetch = async (url, {signal}) => new Response(new ReadableStream({
              start(controller) { streams.push({signal, controller}); },
            }));
            function finish({controller}, content) {
              const event = JSON.stringify({choices:[{delta:{content}}]});
              controller.enqueue(Buffer.from('data: ' + event + '\n\ndata: [DONE]\n\n'));
              controller.close();
            }
            $('c-model').value = 'first';
            const first = submit('chat-form');
            await new Promise(setImmediate);
            $('c-model').value = 'second';
            const second = submit('chat-form');
            assert.equal(streams.length, 2);
            assert.ok(streams[0].signal.aborted);
            finish(streams[0], 'stale');
            await first;
            assert.equal($('chat-out').textContent, '');
            assert.match($('chat-status').textContent, /Streaming from second/);
            assert.equal($('btn-chat').disabled, true);
            finish(streams[1], 'current');
            await second;
            assert.equal($('chat-out').textContent, 'current');
            assert.match($('chat-status').textContent, /^Done:/);
            assert.equal($('btn-chat').disabled, false);
        """)


class DashboardTests(unittest.TestCase):
    def test_post_rejects_invalid_framing_before_dispatch(self):
        ctrl = mock.Mock()
        ctrl.unload_model.return_value = {}
        limit = 64 * 1024 * 1024
        # Leave the write side open for header errors. Waiting for a body here
        # would time out, and sending 100 Continue first would fail the status check.
        cases = (
            (f"Content-Length: {limit + 1}\r\nExpect: 100-continue", None, 413),
            ("Content-Length: " + "9" * 5000, None, 413),
            ("Content-Length: invalid", None, 400),
            ("Content-Length: -1", None, 400),
            ("Content-Length: +2", None, 400),
            ("Content-Length: 0\r\nContent-Length: 2", None, 400),
            ("Transfer-Encoding: chunked", None, 400),
            ("Transfer-Encoding: chunked\r\nContent-Length: 2", None, 400),
            ("Content-Length: 4", b"{}", 400),
            (f"Content-Length: {limit}", b"{}", 400),
        )
        with serve(daemon.make_handler(ctrl)) as port:
            for fields, body, expected in cases:
                with self.subTest(fields=fields[:60]), socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                    sock.sendall(f"POST /admin/models/unload HTTP/1.1\r\nHost: localhost\r\n{fields}\r\n\r\n".encode())
                    if body is not None:
                        sock.sendall(body)
                        sock.shutdown(socket.SHUT_WR)
                    with sock.makefile("rb") as stream:
                        self.assertEqual(int(stream.readline().split()[1]), expected)
                        headers = http.client.parse_headers(stream)
                        self.assertEqual(headers.get_content_type(), "application/json")
                        self.assertIn("error", json.loads(stream.read(int(headers["Content-Length"]))))
        ctrl.unload_model.assert_not_called()

    def test_unload_all_requires_a_boolean(self):
        ctrl = mock.Mock()
        ctrl.unload_model.return_value = {}
        with serve(daemon.make_handler(ctrl)) as port:
            for value in ("false", "true", 0, 1):
                status, _, data = request(port, "POST", "/admin/models/unload", {"slot": "one", "all": value})
                self.assertEqual(status, 400)
                self.assertIn("all must be a boolean", data["error"])
            ctrl.unload_model.assert_not_called()
            for value in (False, True):
                self.assertEqual(request(port, "POST", "/admin/models/unload", {"slot": "one", "all": value})[0], 200)
                ctrl.unload_model.assert_called_with(slot="one", unload_all=value)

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

    def test_multimodal_controls_and_quick_test_are_self_contained(self):
        with serve(daemon.make_handler(mock.Mock())) as port:
            status, _, raw = request(port, "GET", "/ui")
        self.assertEqual(status, 200)
        html = raw.decode()
        controls = Controls()
        controls.feed(html)
        self.assertFalse(controls.external)
        for label, key in (("Vision", "vision"), ("Video", "video"), ("Audio", "audio_helper"),
                           ("Vision Helper", "vision_helper")):
            self.assertIn(f"['{label}', caps.{key}", html)
        for name in ("f-use_vision", "f-vision_helper", "f-vision_helper_mode", "f-audio_helper", "f-video_audio", "btn-ocr",
                     "btn-asr", "mm-dropzone", "mm-chip", "mm-preview", "mm-remove", "mm-transcribe"):
            self.assertIn(name, controls.elements)
        _, attrs = controls.elements["mm-file"]
        self.assertEqual(attrs["type"], "file")
        for mime in ("image/png", "image/jpeg", "image/webp", "image/svg+xml", "video/mp4", "video/webm",
                     "audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"):
            self.assertIn(mime, attrs["accept"].split(","))
        for needle in ("addEventListener('drop'", "image_url", "video_url", "input_audio", "Transcribe Audio",
                       "/v1/admin/load", "/v1/chat/completions", "/v1/audio/transcriptions", "qwen3.5-4b", "asr"):
            self.assertIn(needle, html)

    def test_transcription_preserves_multipart_bytes_and_boundary_on_active_slot(self):
        seen = []

        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.append((self.path, self.headers, body))
                raw = b'{"text":"hello"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        content_type = "multipart/form-data; boundary=wave16z"
        hop_headers = {
            "Expect": "100-continue", "Connection": "keep-alive, X-Local", "X-Local": "private",
            "Keep-Alive": "timeout=5", "Proxy-Authorization": "test", "Proxy-Authenticate": "test",
            "TE": "trailers", "Trailer": "Digest", "Trailers": "Digest", "Upgrade": "test",
        }
        upload = (b'--wave16z\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n'
                  b'--wave16z\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
                  b'Content-Type: audio/wav\r\n\r\nRIFF\x00\xff\x80\x00WAVE\r\n--wave16z--\r\n')
        with serve(Worker) as upstream, serve(daemon.make_handler(ctrl)) as port:
            ctrl.slots["other"] = daemon.ManagedSlot("other", mock.Mock(alive=True))
            active = mock.Mock(alive=True)
            active.plan.model_id, active.plan.port = "fixture", upstream
            ctrl.slots["active"] = daemon.ManagedSlot("active", active)
            ctrl.primary_slot = "active"
            for path in ("/v1/audio/transcriptions", "/audio/transcriptions"):
                status, headers, data = request(port, "POST", path, upload, {"Content-Type": content_type, **hop_headers})
                self.assertEqual((status, data, headers["X-B70-Slot"]), (200, {"text": "hello"}, "active"))
                route, forwarded, body = seen[-1]
                self.assertEqual((route, forwarded["Content-Type"], body), (path, content_type, upload))
                self.assertEqual(forwarded["Content-Length"], str(len(upload)))
                for name in hop_headers:
                    self.assertNotIn(name, forwarded)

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
        flags = ("--tool-dialect", "--mtp-weights", "--dflash", "--dflash-spec", "--p2p", "--mode",
                 "--vision", "--vision-helper", "--vision-helper-card", "--vision-helper-mode",
                 "--audio-helper", "--video-audio")
        script.write_text("\n".join(f"ap.add_argument('{flag}')" for flag in flags))
        (script.parent / "audio_helper_server.py").touch()
        self.projector = bundle / "mmproj.gguf"
        entry = catalog.ModelEntry(id="fixture", name="Fixture", tier=1, engine="b70-universal",
                                   architecture="qwen4exp", local_path=str(model), vision_path=str(self.projector))
        self.ctrl = daemon.DaemonController("127.0.0.1", 8001)
        stack.enter_context(mock.patch.object(daemon, "resolve_model", return_value=entry))
        stack.enter_context(mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle))
        stack.enter_context(mock.patch.object(planner, "find_ctxkeeper", return_value="ctxkeeper.py"))
        stack.enter_context(mock.patch.object(planner, "build_sycl_env", return_value={}))
        stack.enter_context(mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])))
        stack.enter_context(mock.patch.object(self.ctrl, "status", return_value={"status": "ok"}))
        self.stop = stack.enter_context(mock.patch.object(daemon, "stop_worker"))
        self.start = stack.enter_context(mock.patch.object(daemon, "start_worker"))
        self.port = stack.enter_context(serve(daemon.make_handler(self.ctrl)))

    def load(self, **settings):
        return request(self.port, "POST", "/admin/models/load", {"model": "fixture", **settings})

    def test_active_transcription_prevents_worker_replacement_until_finished(self):
        release = threading.Event()

        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                release.wait(5)

        with serve(Worker) as upstream:
            handle = mock.Mock(alive=True)
            handle.plan.model_id, handle.plan.port = "fixture", upstream
            slot = daemon.ManagedSlot("fixture", handle)
            self.ctrl.slots[slot.name] = slot
            self.ctrl.primary_slot = slot.name
            for path in ("/v1/audio/transcriptions", "/audio/transcriptions"):
                release.clear()
                with contextlib.closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)) as conn:
                    conn.request("POST", path, b"audio")
                    with conn.getresponse() as resp:
                        try:
                            self.assertEqual(resp.status, 200)
                            self.assertEqual(slot.in_flight, 1)
                            self.assertEqual(self.ctrl.metrics_snapshot()["requests_active"], 1)
                            self.assertEqual(self.load()[0], 409)
                        finally:
                            release.set()
                        resp.read()  # Close-delimited response ends after finish_request.
                self.assertEqual(slot.in_flight, 0)
                self.assertEqual(self.ctrl.metrics_snapshot()["requests_active"], 0)
            self.assertEqual(self.ctrl.metrics_snapshot()["requests_total"], 2)
            self.stop.assert_not_called()
            self.start.assert_not_called()

    def test_auto_switch_resolves_explicit_miss_even_with_one_worker(self):
        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()

        with serve(Worker) as upstream, mock.patch.object(daemon.time, "sleep"):
            old = mock.Mock(alive=True)
            old.plan.model_id, old.plan.port, old.plan.reserved_cards = "old", upstream, {0}
            self.ctrl.slots["alias"] = daemon.ManagedSlot("alias", old)
            self.ctrl.primary_slot = "alias"
            self.assertIs(self.ctrl.route_slot("fixture").handle, old)
            self.ctrl.auto_switch = True
            for query in (None, "alias", "old", "old-chat"):
                self.assertIs(self.ctrl.route_slot(query).handle, old)
            path = "/v1/chat/completions"
            with mock.patch.object(daemon, "resolve_model", side_effect=KeyError("missing")):
                self.assertEqual(request(self.port, "POST", path, {"model": "missing"})[0], 404)
            self.stop.assert_not_called()

            self.start.side_effect = lambda plan, **kw: mock.Mock(plan=plan, alive=True)
            with mock.patch.object(daemon, "pick_free_port", return_value=upstream):
                status, headers, _ = request(self.port, "POST", path, {"model": "fixture"})
            self.assertEqual((status, headers["X-B70-Model"]), (200, "fixture"))
            self.stop.assert_called_once_with(old)
            self.start.assert_called_once()

    def test_admin_load_vision_default_and_boolean_validation(self):
        self.projector.touch()
        for value in (0, 1, "true", "false", "off", None, [], {}):
            with self.subTest(value=value):
                status, _, data = self.load(use_vision=value)
                self.assertEqual(status, 400)
                self.assertIn("use_vision", data["error"])
        self.start.assert_not_called()
        self.start.side_effect = lambda plan, **kw: mock.Mock(plan=plan, alive=True)
        with mock.patch.object(daemon.time, "sleep"):
            for settings, enabled in (({}, True), ({"use_vision": "auto"}, True),
                                      ({"use_vision": False}, False), ({"use_vision": True}, True)):
                status, _, data = self.load(**settings)
                self.assertEqual(status, 200, data)
                self.assertEqual("--vision" in self.start.call_args.args[0].command, enabled)

    def test_dashboard_load_alias_applies_helpers_instead_of_auto_vision(self):
        self.projector.touch()
        payload = dict(model="fixture", use_vision="auto", vision_helper="qwen3.5-4b", vision_helper_mode="ocr",
                       audio_helper="asr", video_audio=True, keep_existing=True)
        with mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0, 1])):
            status, headers, data = request(self.port, "POST", "/v1/admin/load", payload)
        self.assertEqual(status, 200, data)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        plan = self.start.call_args.args[0]
        self.assertNotIn("--vision", plan.command)
        self.assertEqual(plan.vision_helper_card, 1)
        for flag, value in (("--vision-helper", "qwen3.5-4b"), ("--vision-helper-mode", "ocr"), ("--audio-helper", "asr")):
            self.assertEqual(plan.command[plan.command.index(flag) + 1], value)
        self.assertIn("--video-audio", plan.command)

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
