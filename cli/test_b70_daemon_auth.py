"""Daemon bind policy, HTTP authentication and CLI forwarding."""
import contextlib
import http.client
import io
import json
import os
import tempfile
import threading
import unittest
from unittest import mock

from b70_cli import daemon, main


class DaemonAuthTests(unittest.TestCase):
    def test_external_bind_requires_key_before_loading_or_creating_socket(self):
        with (mock.patch.dict(os.environ, {"B70_API_KEY": " "}),
              mock.patch.object(daemon, "ThreadingHTTPServer") as http_server,
              mock.patch.object(main, "_ensure_model_present") as load,
              mock.patch.object(main.subprocess, "Popen") as spawn,
              contextlib.redirect_stderr(io.StringIO()) as err):
            for host in ("0.0.0.0", "::", "192.0.2.1", "example.test", ""):
                with self.subTest(host=host):
                    self.assertEqual(daemon.run_daemon(host=host), 2)
            self.assertEqual(main.main(["daemon", "example", "-d", "--host", "0.0.0.0"]), 2)
            self.assertIn("--allow-unauthenticated", err.getvalue())
            self.assertIn("B70_API_KEY", err.getvalue())
            http_server.assert_not_called()
            load.assert_not_called()
            spawn.assert_not_called()

    def test_loopback_and_opt_in_bind(self):
        with mock.patch.object(main, "run_daemon", return_value=0) as run, mock.patch.dict(os.environ, {"B70_API_KEY": ""}):
            for host in ("127.0.0.1", "localhost", "::1"):
                with self.subTest(host=host):
                    self.assertEqual(main.main(["serve", "--host", host, "--port", "8001"]), 0)
                    self.assertEqual(run.call_args.kwargs["api_key"], "")
            self.assertEqual(main.main(["daemon", "--host", "0.0.0.0", "--port", "8001", "--allow-unauthenticated"]), 0)
            self.assertTrue(run.call_args.kwargs["allow_unauthenticated"])
            with mock.patch.dict(os.environ, {"B70_API_KEY": "env-test-key"}):
                self.assertEqual(main.main(["serve", "--host", "0.0.0.0", "--port", "8001"]), 0)
                self.assertEqual(run.call_args.kwargs["api_key"], "env-test-key")

    def test_detached_child_and_readiness_probe_receive_configured_key(self):
        with (tempfile.TemporaryDirectory() as home,
              mock.patch.dict(os.environ, {"B70_HOME": home, "B70_API_KEY": "env-test-key"}),
              mock.patch.object(main.subprocess, "Popen") as spawn,
              mock.patch.object(main, "_http_json", return_value={}) as probe,
              contextlib.redirect_stdout(io.StringIO())):
            spawn.return_value.poll.return_value = None
            self.assertEqual(main.main(["daemon", "-d", "--host", "::", "--port", "8001",
                                        "--allow-unauthenticated", "--api-key", "cli-test-key"]), 0)
            self.assertIn("--allow-unauthenticated", spawn.call_args.args[0])
            self.assertNotIn("cli-test-key", spawn.call_args.args[0])
            self.assertEqual(spawn.call_args.kwargs["env"]["B70_API_KEY"], "cli-test-key")
            probe.assert_called_once_with("http://[::1]:8001/admin/status", timeout=2.0, api_key="cli-test-key")

    def test_bearer_required_for_api_and_control_with_public_health(self):
        ctrl = mock.Mock()
        ctrl.status.return_value = {"active": None, "daemon": {}}
        ctrl.unload_model.return_value = {"status": "unloaded"}
        ctrl.openai_models_list.return_value = {"data": []}
        with daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl, "test-key")) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            try:
                def request(method, path, auth=None, content_type=None):
                    headers = {}
                    if auth:
                        headers["Authorization"] = auth
                    if content_type:
                        headers["Content-Type"] = content_type
                    with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=3)) as conn:
                        conn.request(method, path, headers=headers)
                        resp = conn.getresponse()
                        return resp.status, resp.getheader("WWW-Authenticate"), json.loads(resp.read())

                self.assertEqual(request("GET", "/health")[0], 200)
                for method, path, header in [
                    ("GET", "/admin/status", None), ("GET", "/v1/models", "Basic test-key"),
                    ("POST", "/admin/models/unload", "Bearer wrong"), ("POST", "/v1/completions", None),
                    ("DELETE", "/health", None),
                ]:
                    with self.subTest(method=method, path=path):
                        status, challenge, body = request(method, path, header)
                        self.assertEqual((status, challenge), (401, "Bearer"))
                        self.assertEqual(body["error"]["type"], "authentication_error")
                ctrl.unload_model.assert_not_called()
                ctrl.openai_models_list.assert_not_called()
                self.assertEqual(
                    request("POST", "/admin/models/unload", "Bearer test-key", "application/json")[0],
                    200,
                )
                ctrl.unload_model.assert_called_once_with(slot=None, unload_all=False)
                with mock.patch.dict(os.environ, {"B70_API_KEY": "test-key"}):
                    models = main._http_json(f"http://127.0.0.1:{server.server_port}/v1/models", timeout=3)
                self.assertEqual(models, {"data": []})
            finally:
                server.shutdown()
                thread.join()
