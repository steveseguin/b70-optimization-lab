"""Exercise the documented pipe-to-Bash CLI installer without external downloads."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest


ROOT = Path(__file__).resolve().parent.parent
INSTALLER = ROOT / "scripts" / "install-b70.sh"
FINAL_MODULE = "/cli/b70_cli/main.py"


@unittest.skipUnless(shutil.which("bash") and shutil.which("curl"), "installer requires Bash and curl")
class TestB70Installer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="b70 install ")
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.data = self.home / "custom b70 home"
        self.bin = self.home / "custom bin"
        self.launcher = self.bin / "b70"
        self.env = {
            **os.environ,
            "HOME": str(self.home),
            "B70_HOME": str(self.data),
            "B70_BIN_DIR": str(self.bin),
            "B70_MODELS_DIR": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "B70_RAW_BASE": ROOT.as_uri(),
            "NO_PROXY": "127.0.0.1",
            "no_proxy": "127.0.0.1",
        }

    def install(self, base=None, *, local_checkout=False):
        env = self.env | ({"B70_RAW_BASE": base} if base else {})
        return subprocess.run(
            ["bash", str(INSTALLER)] if local_checkout else ["bash"],
            input=None if local_checkout else INSTALLER.read_bytes(),
            env=env, cwd=self.home, capture_output=True, timeout=30,
        )

    def call(self, *args, launcher=None):
        return subprocess.run(
            [str(launcher or self.launcher), *args], env=self.env, cwd=self.home,
            capture_output=True, text=True, timeout=10,
        )

    def assert_working_cli(self, launcher=None):
        version = self.call("--version", launcher=launcher)
        self.assertEqual(version.returncode, 0, version.stderr)
        self.assertRegex(version.stdout, r"b70 \d+\.\d+\.\d+")
        catalog = self.call("list", "--json", launcher=launcher)
        self.assertEqual(catalog.returncode, 0, catalog.stderr)
        self.assertIn("qwen4-35b-a3b", {entry["id"] for entry in json.loads(catalog.stdout)})
        return version.stdout.strip()

    @staticmethod
    def package_contents(launcher):
        package = launcher.parent
        return {
            path.relative_to(package).as_posix(): path.read_bytes()
            for path in (launcher, *(package / "b70_cli").glob("*.py"))
        }

    def make_legacy_install(self):
        cli = self.data / "cli"
        shutil.copytree(ROOT / "cli" / "b70_cli", cli / "b70_cli", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(ROOT / "cli" / "b70", cli / "b70")
        (cli / "b70").chmod(0o755)  # The legacy installer made its copy executable.
        self.bin.mkdir()
        self.launcher.symlink_to(cli / "b70")
        return cli / "b70"

    @contextmanager
    def serve_fixture(self, behavior):
        payloads = {
            "/" + path.relative_to(ROOT).as_posix(): path.read_bytes()
            for path in (ROOT / "cli" / "b70", *(ROOT / "cli" / "b70_cli").glob("*.py"))
        }
        if behavior == "next version":
            payloads["/cli/b70_cli/__init__.py"] = b'__version__ = "9.8.7"\n'
        elif behavior == "invalid":
            payloads[FINAL_MODULE] = b"def invalid(\n"
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests.append(self.path)
                body = payloads.get(self.path)
                if body is None or (self.path == FINAL_MODULE and behavior == "missing"):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                if self.path == FINAL_MODULE and behavior == "partial":
                    self.wfile.write(body[:39])
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self.wfile.write(body)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}", requests
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_pipe_install_can_start_from_an_empty_home(self):
        install = self.install()
        self.assertEqual(install.returncode, 0, install.stderr.decode(errors="replace"))
        self.assert_working_cli()
        steps = [line.strip() for line in install.stdout.decode().splitlines() if line.startswith("  b70 ")]
        self.assertEqual([step.split()[1] for step in steps], ["doctor", "list", "pull", "info", "run"])
        quickstart = (ROOT / "README.md").read_text().split("## 60-second quickstart", 1)[1].split("## ", 1)[0]
        for step in steps:
            self.assertIn(step, quickstart.splitlines())

    def test_failed_upgrade_keeps_active_legacy_package(self):
        old_launcher = self.make_legacy_install()
        old_target = self.launcher.readlink()
        before = self.package_contents(old_launcher)
        old_version = self.assert_working_cli()
        for behavior, expected in (("partial", 18), ("missing", 22), ("invalid", 1)):
            with self.subTest(behavior=behavior), self.serve_fixture(behavior) as (url, requests):
                result = self.install(url)
                self.assertEqual(result.returncode, expected, result.stderr.decode(errors="replace"))
                self.assertEqual(requests[-1], FINAL_MODULE, requests)
                self.assertEqual(self.launcher.readlink(), old_target)
                self.assertEqual(self.package_contents(old_launcher), before)
                self.assertEqual(self.assert_working_cli(), old_version)
                self.assertFalse(list((self.data / "cli-generations").glob("gen.*")))
                self.assertFalse(list(self.bin.glob(".b70-link.*")))

    def test_successful_upgrades_keep_prior_generations_readable(self):
        legacy = self.make_legacy_install()
        original = self.package_contents(legacy)
        original_version = self.assert_working_cli()

        local = self.install(local_checkout=True)
        self.assertEqual(local.returncode, 0, local.stderr.decode(errors="replace"))
        first_generation = self.launcher.resolve()
        self.assertNotEqual(first_generation, legacy)
        self.assertEqual(self.assert_working_cli(), original_version)
        first_bytes = self.package_contents(first_generation)

        with self.serve_fixture("next version") as (url, requests):
            upgrade = self.install(url)
            self.assertEqual(upgrade.returncode, 0, upgrade.stderr.decode(errors="replace"))
            self.assertEqual(requests[-1], FINAL_MODULE, requests)
        self.assertNotEqual(self.launcher.resolve(), first_generation)
        self.assertEqual(self.assert_working_cli(), "b70 9.8.7")
        self.assertEqual(self.package_contents(legacy), original)
        self.assertEqual(self.package_contents(first_generation), first_bytes)
        self.assertEqual(self.assert_working_cli(first_generation), original_version)
        self.assertFalse(list(self.bin.glob(".b70-link.*")))
