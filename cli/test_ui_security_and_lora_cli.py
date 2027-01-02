"""Unit tests for b70d /ui + /admin/* security/auth hardening and native --lora CLI support (#868)."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

from b70_cli import catalog, daemon, main, planner
from b70_cli.dashboard import DASHBOARD_HTML
from test_b70 import _free_b70_report
from test_b70_daemon_stream import serve
from test_dashboard import Controls, DashboardScriptCase


def _raw_request(port: int, method: str, path: str, *, body: bytes | None = None, headers: list[tuple[str, str]] | None = None):
    """Send an HTTP request preserving exact/duplicate headers."""
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
        conn.putrequest(method, path)
        for k, v in (headers or []):
            conn.putheader(k, v)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        with conn.getresponse() as resp:
            raw = resp.read()
            ctype = resp.headers.get_content_type()
            data = json.loads(raw) if raw and ctype == "application/json" else raw
            return resp.status, resp.headers, data


def _mock_handle(upstream: int) -> mock.Mock:
    h = mock.Mock(alive=True, started_at=0.0)
    h.plan.model_id = "sec-model"
    h.plan.model_path = "/tmp/sec.gguf"
    h.plan.port = upstream
    h.plan.ctxkeeper_port = None
    h.plan.backend = "b70-universal"
    h.plan.tier = 1
    h.plan.effective_quality = "lossless"
    h.plan.requested_quality = "lossless"
    h.plan.fidelity_badge = "LOSSLESS"
    h.plan.quality_warning = None
    h.plan.profile = "single"
    h.plan.cards = [0]
    h.plan.vision_helper_card = None
    h.plan.topology_label = "1xB70"
    h.plan.ctx = 8192
    h.plan.concurrency = 1
    h.plan.host_cache_budget = None
    h.plan.lora = []
    h.plan.reserved_cards = set()
    h.base_url.return_value = f"http://127.0.0.1:{upstream}"
    h.ctxkeeper_url.return_value = None
    h.process.pid = 4242
    h.log_path = Path("/tmp/worker.log")
    return h


class DaemonSecurityAndRoutingTests(unittest.TestCase):
    def test_handler_sets_60s_timeout(self):
        handler = daemon.make_handler(mock.Mock())
        self.assertEqual(handler.timeout, 60)

    def test_urlsplit_routing_and_ui_security_headers(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)

        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                raw = json.dumps({"status": "ready", "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with serve(Worker) as upstream, serve(daemon.make_handler(ctrl)) as port:
            ctrl.slots["secondary"] = daemon.ManagedSlot("secondary", _mock_handle(upstream))
            ctrl.primary_slot = "secondary"

            for path in ("/ui", "/ui/", "/ui?tab=1", "/ui/?tab=2"):
                with self.subTest(path=path):
                    status, headers, raw = _raw_request(port, "GET", path)
                    self.assertEqual(status, 200)
                    self.assertEqual(headers.get_content_type(), "text/html")
                    self.assertEqual(headers.get("X-Frame-Options"), "DENY")
                    self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
                    csp = headers.get("Content-Security-Policy") or ""
                    self.assertIn("default-src 'none'", csp)
                    self.assertIn("connect-src 'self'", csp)
                    self.assertIn("frame-ancestors 'none'", csp)
                    self.assertNotIn("http://", csp)
                    self.assertNotIn("https://", csp)
                    self.assertIn(b"b70d Live Dashboard", raw)

            with mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])):
                self.assertEqual(_raw_request(port, "GET", "/admin/catalog?v=1")[0], 200)
                self.assertEqual(_raw_request(port, "GET", "/admin/status?v=1")[0], 200)
                self.assertEqual(_raw_request(port, "GET", "/admin/stats?v=1")[0], 200)
            self.assertEqual(_raw_request(port, "GET", "/v1/models?v=1")[0], 200)

            status, _, data = _raw_request(port, "GET", "/health?model=secondary")
            self.assertEqual(status, 200)
            self.assertEqual(data["path"], "/health")

            status, _, data = _raw_request(port, "GET", "/health?v=1")
            self.assertEqual(status, 200)
            self.assertEqual(data["path"], "/health")

            self.assertEqual(_raw_request(port, "GET", "/health?model=missing")[0], 404)

    def test_csrf_origin_and_content_type_enforced_on_admin_mutations(self):
        ctrl = mock.Mock()
        ctrl.port = 8001
        ctrl.load_model.return_value = {"status": "ok"}
        ctrl.unload_model.return_value = {"status": "ok"}
        payload = b'{"all":true}'

        with serve(daemon.make_handler(ctrl)) as port:
            bad_origins = [
                [("Origin", "https://evil.example")],
                [("Origin", "http://evil.example:8001")],
                [("Origin", f"http://127.0.0.1:{port + 1}")],
                [("Origin", f"http://localhost:{port + 1}")],
                [("Origin", f"https://127.0.0.1:{port}")],
                [("Origin", "null")],
                [("Origin", "")],
                [("Origin", f"http://127.0.0.1:{port}/sub")],
                [("Origin", f"http://user@127.0.0.1:{port}")],
                [("Origin", f"http://127.0.0.1:{port}"), ("Origin", f"http://127.0.0.1:{port}")],
            ]
            for route in ("/admin/models/load", "/admin/models/unload", "/admin/load", "/v1/admin/load"):
                for hdrs in bad_origins:
                    with self.subTest(route=route, origin=hdrs):
                        status, _, _ = _raw_request(
                            port, "POST", route, body=payload,
                            headers=[("Content-Type", "application/json"), *hdrs],
                        )
                        self.assertEqual(status, 403)

            bad_content_types = [
                [],
                [("Content-Type", "text/plain")],
                [("Content-Type", "application/x-www-form-urlencoded")],
                [("Content-Type", "application/json"), ("Content-Type", "application/json")],
            ]
            for route in ("/admin/models/load", "/admin/models/unload", "/admin/models/pull", "/v1/admin/load"):
                for hdrs in bad_content_types:
                    with self.subTest(route=route, ctype=hdrs):
                        status, _, _ = _raw_request(port, "POST", route, body=payload, headers=hdrs)
                        self.assertEqual(status, 415)

            ctrl.load_model.assert_not_called()
            ctrl.unload_model.assert_not_called()

            for origin_hdr in (
                [],
                [("Origin", f"http://127.0.0.1:{port}")],
                [("Origin", f"http://localhost:{port}")],
                [("Origin", f"http://[::1]:{port}")],
            ):
                with self.subTest(allowed_origin=origin_hdr):
                    status, _, _ = _raw_request(
                        port, "POST", "/admin/models/unload?v=1", body=payload,
                        headers=[("Content-Type", "application/json; charset=utf-8"), *origin_hdr],
                    )
                    self.assertEqual(status, 200)
            status, _, _ = _raw_request(
                port, "POST", "/v1/admin/load?v=1", body=b'{"model":"fixture"}',
                headers=[("Content-Type", "application/json"), ("Origin", f"http://127.0.0.1:{port}")],
            )
            self.assertEqual(status, 200)
            ctrl.load_model.assert_called_once_with({"model": "fixture"})

    def test_api_key_exempts_ui_shell_and_health_with_query(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)

        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                raw = b'{"status":"ready"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with serve(Worker) as upstream, serve(daemon.make_handler(ctrl, "secret-token")) as port:
            ctrl.slots["secondary"] = daemon.ManagedSlot("secondary", _mock_handle(upstream))
            ctrl.primary_slot = "secondary"

            for path in ("/ui", "/ui/", "/ui?tab=1", "/health", "/health?model=secondary"):
                with self.subTest(exempt_path=path):
                    self.assertEqual(_raw_request(port, "GET", path)[0], 200)
            # Missing model still returns 404 (not 401), confirming exemption works on /health?model=...
            self.assertEqual(_raw_request(port, "GET", "/health?model=nope")[0], 404)

            for method, path in (
                ("GET", "/admin/status"),
                ("GET", "/admin/catalog"),
                ("GET", "/admin/stats"),
                ("GET", "/admin/stats?stream=1"),
                ("DELETE", "/health"),
                ("POST", "/v1/admin/load"),
                ("POST", "/admin/models/unload"),
            ):
                with self.subTest(protected=(method, path)):
                    hdrs = [("Content-Type", "application/json")] if method == "POST" else []
                    status, _, _ = _raw_request(port, method, path, body=b"{}" if method == "POST" else None, headers=hdrs)
                    self.assertEqual(status, 401)

            with mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])):
                status, _, _ = _raw_request(
                    port, "GET", "/admin/stats",
                    headers=[("Authorization", "Bearer secret-token")],
                )
                self.assertEqual(status, 200)

    def test_sse_stream_exits_promptly_when_closing_set(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        with (
            mock.patch.object(ctrl, "live_stats", return_value={"status": "ok"}),
            serve(daemon.make_handler(ctrl)) as port,
        ):
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
                conn.request("GET", "/admin/stats?stream=1&v=1")
                with conn.getresponse() as resp:
                    self.assertEqual(resp.status, 200)
                    first_line = resp.readline()
                    self.assertTrue(first_line.startswith(b"data: "))
                    t0 = time.monotonic()
                    ctrl.closing.set()
                    rest = resp.read()
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 0.5)
                    self.assertEqual(rest.strip(), b"")


class DashboardAuthAndBadgesScriptTests(DashboardScriptCase):
    def test_api_key_controls_markup_and_auth_polling_fallback(self):
        controls = Controls()
        controls.feed(DASHBOARD_HTML)
        self.assertFalse(controls.external)
        self.assertIn("api-token", controls.elements)
        self.assertIn("btn-auth-apply", controls.elements)

        self.run_dashboard(r"""
            const seen = [];
            const streams = [];
            const FakeES = class FakeES {
              constructor(url) { this.url = url; this.closed = false; streams.push(this); }
              close() { this.closed = true; }
            };
            EventSource = FakeES;
            fetch = async (url, options = {}) => {
              seen.push({url, headers:options.headers || {}, method:options.method || 'GET'});
              if (url === '/admin/catalog' && !options.headers?.Authorization) {
                return {ok:false, status:401, json:async () => ({error:{message:'auth'}})};
              }
              if (url === '/admin/catalog') return {ok:true, status:200, json:async () => ({models:[]})};
              if (url === '/admin/stats') return {ok:true, status:200, json:async () => ({daemon:{pid:1, port:8001}, slots:[], metrics:{}, hardware:{gpus:[]}})};
              return {ok:true, status:200, json:async () => ({})};
            };
            // Re-run startup against the 401-enforcing server stub.
            connectStats();
            await loadCatalog();
            assert.equal(streams.length, 1);
            assert.equal(streams[0].closed, true);
            assert.match($('hdr-meta').textContent, /API key required/i);

            // Apply bearer token: must switch to authenticated fetch polling (no new EventSource).
            $('api-token').value = 'my-secret';
            $('btn-auth-apply').click();
            await new Promise(setImmediate);
            assert.equal(streams.length, 1);
            const cat = seen.find(r => r.url === '/admin/catalog' && r.headers.Authorization === 'Bearer my-secret');
            const stats = seen.find(r => r.url === '/admin/stats' && r.headers.Authorization === 'Bearer my-secret');
            assert.ok(cat);
            assert.ok(stats);

            // Verify load/unload also attach Bearer token.
            $('f-model').value = 'qwen3.5-9b';
            await submit('launch-form');
            assert.ok(seen.some(r => r.url === '/v1/admin/load' && r.headers.Authorization === 'Bearer my-secret'));
            await unloadSlot('qwen3.5-9b');
            assert.ok(seen.some(r => r.url === '/admin/models/unload' && r.headers.Authorization === 'Bearer my-secret'));

            // Clear token so pollTimer does not reschedule.
            $('api-token').value = '';
            clearTimeout(pollTimer);
        """)

    def test_wide_wcb_wide_mtp_and_lora_badges(self):
        self.run_dashboard(r"""
            showEngineHealth({
              capabilities:{sampling:true},
              wide_wcb:true, wide_wcb_steps:12, wide_wcb_slots:4, wide_wcb_tokens:96,
              wide_mtp:true, wide_mtp_steps:7, wide_mtp_rows:14, wide_mtp_tokens:42,
              lora:['a.gguf:0.8', 'b.gguf:0.5'],
            }, '');
            const texts = $('engine-capabilities').children.map(c => c.textContent);
            assert.ok(texts.includes('wide_wcb · on steps=12 slots=4 toks=96'), texts.join(' | '));
            assert.ok(texts.includes('wide_mtp · on steps=7 rows=14 toks=42'), texts.join(' | '));
            assert.ok(texts.includes('LoRA · a.gguf:0.8, b.gguf:0.5'), texts.join(' | '));

            // Absent fields must not render spurious badges.
            showEngineHealth({capabilities:{sampling:true}}, '');
            const plain = $('engine-capabilities').children.map(c => c.textContent);
            assert.equal(plain.some(t => t.includes('wide_wcb') || t.includes('wide_mtp') || t.includes('LoRA')), false);

            // Slot card renders LoRA badge + summary.
            globalThis.Option = function(text, value) { this.text = text; this.value = value; };
            render({
              daemon:{pid:1, port:8001, uptime_s:5, auto_switch:false},
              slots:[{
                slot:'qwen', model:'qwen3.5-9b', tier:1, backend:'b70-universal',
                topology:'1xB70', ctx:8192, concurrency:1, pid:99, in_flight:0,
                fidelity_badge:'LOSSLESS', lora:['C:\\loras\\a.gguf:0.8'],
              }],
              metrics:{}, hardware:{gpus:[]},
            });
            const collect = n => [n.textContent || '', ...(n.children || []).map(collect)].join(' ');
            const cardText = collect($('slots-box').children[0]);
            assert.match(cardText, /LoRA/);
            assert.match(cardText, /a\.gguf:0\.8/);
        """)


class LoraCliPlannerDaemonTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(self.root)}))
        self.server_py = self.root / "serve" / "universal_server.py"
        self.server_py.parent.mkdir(parents=True)
        flags = ("--mode", "--draft", "--mtp", "--slots", "--lora", "--kv", "--ctx")
        self.server_py.write_text("\n".join(f"ap.add_argument('{f}')" for f in flags), encoding="utf-8")
        (self.root / "bin").mkdir()
        (self.root / "bin" / ("b70_engine.exe" if os.name == "nt" else "b70_engine")).write_bytes(b"")
        self.model = self.root / "qwen35.gguf"
        self.model.touch()
        self.draft = self.root / "drafter.gguf"
        self.draft.touch()
        stack.enter_context(mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root))
        stack.enter_context(mock.patch.object(planner, "build_sycl_env", return_value={}))
        stack.enter_context(mock.patch.object(planner, "_preflight_universal_bundle"))

    def _entry(self, arch: str, engine: str = "b70-universal") -> catalog.ModelEntry:
        return catalog.ModelEntry(
            id=f"test-{arch}", name=f"Test {arch}", tier=1, engine=engine,
            architecture=arch, local_path=str(self.model),
        )

    def test_parse_and_validate_lora_specs_windows_safe(self):
        self.assertEqual(planner.parse_lora_spec(r"C:\path\a.gguf:0.8"), (r"C:\path\a.gguf", 0.8))
        self.assertEqual(planner.parse_lora_spec(r"C:\path\a.gguf"), (r"C:\path\a.gguf", 1.0))
        self.assertEqual(planner.parse_lora_spec("D:/dir/b.gguf:1.25"), ("D:/dir/b.gguf", 1.25))
        self.assertEqual(planner.parse_lora_spec("/opt/a.gguf:-0.5"), ("/opt/a.gguf", -0.5))
        self.assertEqual(planner.parse_lora_spec("/opt/a.gguf:0.0"), ("/opt/a.gguf", 0.0))
        self.assertEqual(planner.parse_lora_spec("/opt/a.gguf:1e-2"), ("/opt/a.gguf", 0.01))

        for bad in ("", "-bad.gguf", "a.gguf:nan", "a.gguf:inf", "a.gguf:abc", "a.gguf:1e-50", "a\nb.gguf", ":0.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    planner.parse_lora_spec(bad)
        with self.assertRaises(ValueError):
            planner.validate_lora_args("not-a-list.gguf")  # type: ignore[arg-type]

    def test_planner_accepts_qwen35_and_qwen35moe_single_card_and_warns_combos(self):
        plan_q35 = planner.build_launch_plan(
            self._entry("qwen35"),
            planner.LaunchOptions(cards=[0], lora=["/tmp/one.gguf:0.5", "/tmp/two.gguf"]),
            free_cards=[0],
        )
        self.assertEqual(plan_q35.lora, ["/tmp/one.gguf:0.5", "/tmp/two.gguf"])
        idxs = [i for i, tok in enumerate(plan_q35.command) if tok == "--lora"]
        self.assertEqual([plan_q35.command[i + 1] for i in idxs], ["/tmp/one.gguf:0.5", "/tmp/two.gguf"])
        self.assertIn("lora=2", plan_q35.topology_label)
        self.assertIsNone(plan_q35.quality_warning)

        plan_win = planner.build_launch_plan(
            self._entry("qwen35moe"),
            planner.LaunchOptions(cards=[0], lora=[r"C:\path\a.gguf:0.8"]),
            free_cards=[0],
        )
        self.assertEqual(plan_win.command[plan_win.command.index("--lora") + 1], r"C:\path\a.gguf:0.8")

        plan_warn = planner.build_launch_plan(
            self._entry("qwen35"),
            planner.LaunchOptions(cards=[0], lora=["/tmp/a.gguf:0.8"], draft=str(self.draft), slots=2),
            free_cards=[0],
        )
        self.assertIsNotNone(plan_warn.quality_warning)
        self.assertIn("--draft/--mtp", plan_warn.quality_warning)
        self.assertIn("--slots 2", plan_warn.quality_warning)

        plan_mtp_warn = planner.build_launch_plan(
            self._entry("qwen35"),
            planner.LaunchOptions(cards=[0], lora=["/tmp/a.gguf:0.8"], mtp=2, draft=str(self.draft)),
            free_cards=[0],
        )
        self.assertIn("--draft/--mtp", plan_mtp_warn.quality_warning or "")

    def test_planner_rejects_non_qwen35_multicard_and_legacy_server(self):
        for arch in ("gemma4", "qwen4exp", "deepseek41", "llama"):
            with self.subTest(arch=arch):
                with self.assertRaises(ValueError):
                    planner.build_launch_plan(
                        self._entry(arch),
                        planner.LaunchOptions(cards=[0], lora=["/tmp/a.gguf:0.8"]),
                        free_cards=[0],
                    )
        with self.assertRaisesRegex(ValueError, "qwen35"):
            planner.build_launch_plan(
                self._entry("inkling2_loop", engine="inkling2"),
                planner.LaunchOptions(cards=[0], lora=["/tmp/a.gguf:0.8"]),
                free_cards=[0],
            )
        with self.assertRaisesRegex(ValueError, "qwen35"):
            planner.build_launch_plan(
                self._entry("llama", engine="llama-server"),
                planner.LaunchOptions(cards=[0], lora=["/tmp/a.gguf:0.8"]),
                free_cards=[0],
            )
        with self.assertRaisesRegex(ValueError, "1 card per replica"):
            planner.build_launch_plan(
                self._entry("qwen35moe"),
                planner.LaunchOptions(cards=[0, 1], lora=["/tmp/a.gguf:0.8"]),
                free_cards=[0, 1],
            )

        self.server_py.write_text("ap.add_argument('--mode')\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "--lora"):
            planner.build_launch_plan(
                self._entry("qwen35"),
                planner.LaunchOptions(cards=[0], lora=["/tmp/a.gguf:0.8"]),
                free_cards=[0],
            )

    def test_cli_to_daemon_to_planner_threading(self):
        parser = main.build_parser()
        for subcmd in ("run", "serve", "plan", "switch", "load"):
            args = parser.parse_args([subcmd, "qwen3.5-9b", "--lora", r"C:\path\a.gguf:0.8", "--lora", "/tmp/b.gguf"])
            self.assertEqual(args.lora, [r"C:\path\a.gguf:0.8", "/tmp/b.gguf"])
            self.assertEqual(main._opts_from_args(args).lora, [r"C:\path\a.gguf:0.8", "/tmp/b.gguf"])

        with self.assertRaisesRegex(ValueError, "initial model"):
            main.cmd_serve(parser.parse_args(["serve", "--lora", "/tmp/a.gguf"]))

        entry = self._entry("qwen35")
        with (
            mock.patch.object(main, "_ensure_model_present", return_value=entry),
            mock.patch.object(main, "run_daemon", return_value=0) as run_d,
        ):
            rc = main.cmd_serve(parser.parse_args([
                "serve", "test-qwen35", "--lora", r"C:\path\a.gguf:0.8", "--lora", "/tmp/b.gguf",
            ]))
            self.assertEqual(rc, 0)
            initial = run_d.call_args.kwargs["initial_load"]
            self.assertEqual(initial["lora"], [r"C:\path\a.gguf:0.8", "/tmp/b.gguf"])

        with (
            mock.patch.object(main, "_ensure_model_present", return_value=entry),
            mock.patch.object(main.subprocess, "Popen") as popen,
            mock.patch.object(main, "_http_json", return_value={"daemon": {}, "active": {"model": "test-qwen35", "backend": "b70-universal", "topology": "1xB70", "fidelity_badge": "LOSSLESS"}}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            popen.return_value.poll.return_value = None
            rc = main.cmd_serve(parser.parse_args([
                "serve", "test-qwen35", "-d", "--port", "8001", "--lora", r"C:\path\a.gguf:0.8", "--lora", "/tmp/b.gguf",
            ]))
            self.assertEqual(rc, 0)
            spawn_cmd = popen.call_args.args[0]
            idxs = [i for i, tok in enumerate(spawn_cmd) if tok == "--lora"]
            self.assertEqual([spawn_cmd[i + 1] for i in idxs], [r"C:\path\a.gguf:0.8", "/tmp/b.gguf"])

        with mock.patch.object(main, "_http_json", return_value={"slots": [{"slot": "test-qwen35", "model": "test-qwen35", "backend": "b70-universal", "topology": "1xB70", "fidelity_badge": "LOSSLESS"}]}) as post:
            main.cmd_switch(parser.parse_args(["switch", "test-qwen35", "--lora", "/tmp/a.gguf:0.5"]))
            self.assertEqual(post.call_args.kwargs["payload"]["lora"], ["/tmp/a.gguf:0.5"])

        # Feed initial_load into real DaemonController.load_model -> build_launch_plan -> _slot_dict.
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        captured = {}

        def _fake_start(plan, **_kw):
            captured["plan"] = plan
            h = mock.Mock(plan=plan, alive=True, started_at=0.0)
            h.base_url.return_value = "http://127.0.0.1:18888"
            h.ctxkeeper_url.return_value = None
            h.process.pid = 1234
            h.log_path = self.root / "w.log"
            return h

        with (
            mock.patch.object(daemon, "resolve_model", return_value=entry),
            mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])),
            mock.patch.object(daemon, "start_worker", side_effect=_fake_start),
        ):
            st = ctrl.load_model(initial)

        plan = captured["plan"]
        self.assertEqual(plan.lora, [r"C:\path\a.gguf:0.8", "/tmp/b.gguf"])
        idxs = [i for i, tok in enumerate(plan.command) if tok == "--lora"]
        self.assertEqual([plan.command[i + 1] for i in idxs], [r"C:\path\a.gguf:0.8", "/tmp/b.gguf"])
        self.assertEqual(st["slots"][0]["lora"], [r"C:\path\a.gguf:0.8", "/tmp/b.gguf"])

    def test_auto_mtp_skipped_when_lora_active(self):
        entry = self._entry("qwen35")
        backend = planner.B70UniversalAdapter()
        with (
            mock.patch.object(planner, "embedded_mtp_layers", return_value=1),
            mock.patch.object(planner, "supports_embedded_mtp", return_value=True),
            mock.patch("b70_cli.downloader.supports_embedded_mtp", return_value=True),
        ):
            # Without LoRA: auto-MTP defaults to depth 2 on single-slot Qwen3.5 with nextn.
            plan_no_lora = backend.plan(
                entry,
                planner.LaunchOptions(cards=[0], use_lora=False),
                free_cards=[0],
            )
            self.assertIn("--mtp", plan_no_lora.command)
            self.assertEqual(
                plan_no_lora.command[plan_no_lora.command.index("--mtp") + 1], "2"
            )

            # With LoRA active (e.g. ajax-9b): auto-MTP must NOT be auto-enabled.
            plan_with_lora = backend.plan(
                entry,
                planner.LaunchOptions(cards=[0], lora=["/tmp/ajax-adapter.gguf:1.0"]),
                free_cards=[0],
            )
            self.assertNotIn("--mtp", plan_with_lora.command)
            self.assertIn("--lora", plan_with_lora.command)

            # Explicit --mtp N still wins when caller explicitly asks for it.
            plan_explicit_mtp = backend.plan(
                entry,
                planner.LaunchOptions(
                    cards=[0], lora=["/tmp/ajax-adapter.gguf:1.0"], mtp=2
                ),
                free_cards=[0],
            )
            self.assertIn("--mtp", plan_explicit_mtp.command)


if __name__ == "__main__":
    unittest.main()
