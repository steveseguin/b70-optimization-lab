"""CPU-only checks for #438 from b70 argument parsing through the daemon proxy."""
import concurrent.futures as futures
import contextlib
import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from .b70_cli import daemon, main
else:
    from b70_cli import daemon, main

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arcane" / "serve"))
import universal_server as server


class AdmissionProxyTests(unittest.TestCase):
    def listen(self, handler):
        listener = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=listener.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(listener.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(listener.shutdown)
        return listener.server_port

    def setUp(self):
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.entered, self.resume = threading.Event(), threading.Event()

        def generate(*args, **kwargs):
            self.entered.set()
            self.resume.wait(10)
            return 0, "stop"

        self.generate = Mock(side_effect=generate)
        worker = SimpleNamespace(arch="phi3", ctx=1024, slots=1, eos_id=-1, generate_with_reason=self.generate)
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        tokenizer = SimpleNamespace(encode=lambda *args, **kw: [65])
        port = self.listen(server.make_http_handler(pool, tokenizer, "mock", "actual", ["0"], 0, max_in_flight=1))
        plan = SimpleNamespace(port=port, model_id="actual", ctxkeeper_port=None)
        handle = SimpleNamespace(plan=plan, alive=True)
        self.ctrl = daemon.DaemonController("127.0.0.1", 0)
        self.ctrl.slots["alias"] = daemon.ManagedSlot("alias", handle, cors_origins="*")
        self.ctrl.primary_slot = "alias"
        self.port = self.listen(daemon.make_handler(self.ctrl))
        self.addCleanup(self.resume.set)

    def post(self, path, **payload):
        body = json.dumps({"model": "alias", **payload}).encode()
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)) as conn:
            conn.request("POST", path, body, {"Content-Type": "application/json", "Origin": "https://example.org"})
            with conn.getresponse() as resp:
                return resp.status, resp.headers, resp.read()

    def test_upstream_busy_status_headers_and_exact_body_survive_proxy(self):
        openai = b'{"error":{"code":"server_busy","message":"Generation capacity is full."}}'
        anthropic = b'{"type":"error","error":{"type":"overloaded_error","message":"Generation capacity is full."}}'
        ollama = b'{"error":"Generation capacity is full."}'
        with futures.ThreadPoolExecutor(1) as executor:
            first = executor.submit(self.post, "/v1/completions", prompt="A")
            try:
                self.assertTrue(self.entered.wait(3))
                for path, stream, expected in (
                    ("/v1/chat/completions", True, openai), ("/v1/completions", False, openai),
                    ("/v1/messages", True, anthropic), ("/v1/responses", True, openai),
                    ("/api/chat", True, ollama), ("/api/generate", False, ollama),
                ):
                    with self.subTest(path=path):
                        status, headers, raw = self.post(path, stream=stream)
                        self.assertEqual((status, raw), (503, expected))
                        self.assertEqual(headers["Content-Type"], "application/json")
                        self.assertEqual(headers.get_all("Retry-After"), ["1"])
                        self.assertEqual(headers.get_all("X-Arcane-Admission"), ["rejected"])
                        self.assertEqual(headers["X-B70-Slot"], "alias")
                        for name in ("Retry-After", "X-Arcane-Admission"):
                            self.assertIn(name, headers["Access-Control-Expose-Headers"])
                # Model sendall reporting a broken pipe while an early 503 is
                # already available, regardless of the local TCP buffer size.
                request = http.client.HTTPConnection.request
                upstream = self.ctrl.slots["alias"].handle.plan.port
                uploads = []

                def interrupted(conn, *args, **kwargs):
                    request(conn, *args, **kwargs)
                    if conn.port == upstream:
                        uploads.append(conn.port)
                        raise BrokenPipeError()

                with patch.object(http.client.HTTPConnection, "request", interrupted):
                    status, headers, raw = self.post("/v1/completions", prompt="x" * (4 << 20), stream=True)
                self.assertEqual(uploads, [upstream])
                self.assertEqual((status, raw), (503, openai))
                self.assertEqual(headers["X-Arcane-Admission"], "rejected")
                self.generate.assert_called_once()
            finally:
                self.resume.set()
            self.assertEqual(first.result()[0], 200)

    def test_other_503s_do_not_gain_retry_signal(self):
        self.generate.side_effect = server.WorkerUnavailable("retired")
        for active in (True, False):
            if not active:
                self.ctrl.slots.clear()
            status, headers, raw = self.post("/v1/completions", prompt="A", stream=True)
            self.assertEqual(status, 503, raw)
            self.assertNotIn("X-Arcane-Admission", headers)
            self.assertNotIn("Retry-After", headers)


class AdmissionCliTests(unittest.TestCase):
    def test_help_default_and_negative_values(self):
        parser = main.build_parser()
        self.assertEqual(parser.parse_args(["serve"]).max_in_flight, 0)
        for subcommand in ("serve", "daemon", "switch", "load"):
            with self.subTest(subcommand=subcommand):
                with contextlib.redirect_stdout(io.StringIO()) as help_, self.assertRaises(SystemExit):
                    parser.parse_args([subcommand, "--help"])
                self.assertIn("--max-in-flight N", help_.getvalue())
                with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_:
                    parser.parse_args([subcommand, "test", "--max-in-flight", "-1"])
                self.assertEqual(exit_.exception.code, 2)
                self.assertIn("--max-in-flight: must be a nonnegative integer", err.getvalue())

    def test_foreground_detached_and_later_loads(self):
        args = ["--port", "8001", "--max-in-flight", "4"]
        status = {"active": dict(model="test", backend="b70-universal", topology="1", fidelity_badge="lossless")}
        with (tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()),
              patch.object(main, "get_b70_home", return_value=Path(tmp)),
              patch.object(main, "_ensure_model_present", return_value=SimpleNamespace(id="test")),
              patch.object(main, "run_daemon", return_value=0) as run,
              patch.object(main, "_http_json", return_value=status) as post,
              patch.object(main.subprocess, "Popen") as spawn):
            self.assertEqual(main.main(["serve", "test", *args]), 0)
            self.assertEqual(run.call_args.kwargs["initial_load"]["max_in_flight"], 4)
            self.assertEqual(main.main(["daemon", *args]), 0)
            self.assertIsNone(run.call_args.kwargs["initial_load"])
            self.assertEqual(run.call_args.kwargs["max_in_flight"], 4)
            spawn.return_value.poll.return_value = None
            self.assertEqual(main.main(["serve", "test", "-d", *args]), 0)
            cmd = spawn.call_args.args[0]
            self.assertEqual(cmd.count("--max-in-flight"), 1)
            self.assertEqual(cmd[cmd.index("--max-in-flight") + 1], "4")
            for command in ("switch", "load"):
                self.assertEqual(main.main([command, "test", *args]), 0)
                self.assertEqual(post.call_args.kwargs["payload"]["max_in_flight"], 4)
                self.assertEqual(main.main([command, "test", "--port", "8001"]), 0)
                self.assertNotIn("max_in_flight", post.call_args.kwargs["payload"])
                self.assertEqual(main.main([command, "test", "--port", "8001", "--max-in-flight", "0"]), 0)
                self.assertEqual(post.call_args.kwargs["payload"]["max_in_flight"], 0)

    def test_invalid_admin_limit_rejected_before_model_lookup(self):
        ctrl = daemon.DaemonController("127.0.0.1", 0)
        with patch.object(daemon, "resolve_model") as resolve:
            for value in (-1, True, 1.5, "2", None):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_in_flight"):
                    ctrl.load_model({"model": "test", "max_in_flight": value})
            resolve.assert_not_called()

    def test_slot_command_inherits_limit_and_checks_bundle_before_replacement(self):
        entry = SimpleNamespace(local_path="test.gguf", id="test", engine="b70-universal", architecture="phi3")
        with (patch.object(daemon, "resolve_model", return_value=entry),
              patch.object(daemon, "run_doctor", return_value=SimpleNamespace(free_b70_cards=[0])),
              patch.object(daemon, "build_launch_plan") as build,
              patch.object(daemon, "stop_worker") as stop, patch.object(daemon, "start_worker") as start,
              patch.object(daemon.DaemonController, "status"), contextlib.redirect_stderr(io.StringIO())):
            plan = build.return_value
            plan.reserved_cards = {0}
            cmd = [sys.executable, str(ROOT / "arcane" / "serve" / "universal_server.py")]
            for default, options, expected in ((0, {}, 0), (3, {}, 3), (3, {"max_in_flight": 0}, 0),
                                               (0, {"max_in_flight": 5}, 5)):
                ctrl = daemon.DaemonController("127.0.0.1", 0, max_in_flight=default)
                plan.command = cmd.copy()
                ctrl.load_model({"model": "test", **options})
                suffix = ["--max-in-flight", str(expected)] if expected else []
                self.assertEqual(start.call_args.args[0].command, cmd + suffix)
            previous = ctrl.slots["test"]
            previous.handle.plan.reserved_cards = {0}
            start.reset_mock()
            for unsupported in (["llama-server"], [sys.executable, "/old/serve/universal_server.py"]):
                plan.command = unsupported
                with self.assertRaisesRegex(ValueError, "--max-in-flight"):
                    ctrl.load_model({"model": "test", "max_in_flight": 1})
                self.assertIs(ctrl.slots["test"], previous)
            start.assert_not_called()
            stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
