"""Exercise startup cleanup via the CLI with a fake replica and real bind."""
import contextlib
import errno
import http.client
import io
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import universal_server as server


class ServerStartupCleanupTests(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(
            has_native_tok=True, arch="qwen4", mtp=0, mtp_adaptive=False,
            spec_kind="none", dflash_spec=None, wire="f32", mode="lossless", kv="f16", slots=1,
        )
        self.pool = SimpleNamespace(
            primary=SimpleNamespace(engine=self.engine),
            replicas=[SimpleNamespace(scheduler=None)], close=Mock(),
        )
        self.tok = SimpleNamespace(close=Mock())
        self.stderr = io.StringIO()
        for resource in (
            patch.object(server, "_spawn_replicas", return_value=self.pool),
            patch.object(server, "NativeEngineTokenizer", return_value=self.tok),
            patch.object(server.signal, "signal"),
            contextlib.redirect_stderr(self.stderr),
        ):
            self._enter(resource)

    def _enter(self, resource):
        resource.__enter__()
        self.addCleanup(resource.__exit__, None, None, None)

    @staticmethod
    def run_main(port=0, *extra):
        return server.main([
            "--engine-bin", "fixture", "--model", "fixture.gguf",
            "--host", "127.0.0.1", "--port", str(port), *extra,
        ])

    def test_occupied_port_closes_pool_and_legacy_tokenizer(self):
        self.engine.has_native_tok = False
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as listener:
            helper = Path(tmp) / "fake-tokhelper"
            helper.touch()
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with patch.object(server, "TokHelper", return_value=self.tok):
                with self.assertRaises(OSError) as failure:
                    self.run_main(listener.getsockname()[1], "--tokhelper", str(helper))
            if os.name == "nt":
                # WinSock may report WSAEACCES for an exclusively bound port.
                self.assertIn(failure.exception.winerror, (10013, 10048))
            else:
                self.assertEqual(failure.exception.errno, errno.EADDRINUSE)
        self.pool.close.assert_called_once_with()
        self.tok.close.assert_called_once_with()

    def test_tokenizer_initialization_failure_closes_pool(self):
        error = ValueError("bad native vocabulary")
        server.NativeEngineTokenizer.side_effect = error
        with self.assertRaises(ValueError) as failure:
            self.run_main()
        self.assertIs(failure.exception, error)
        self.pool.close.assert_called_once_with()
        self.tok.close.assert_not_called()

    def test_initialization_error_survives_close_error(self):
        error = ValueError("bad native vocabulary")
        server.NativeEngineTokenizer.side_effect = error
        self.pool.close.side_effect = RuntimeError("engine cleanup failed")
        with self.assertRaises(ValueError) as failure:
            self.run_main()
        self.assertIs(failure.exception, error)
        self.pool.close.assert_called_once_with()
        self.assertIn("engine cleanup failed", self.stderr.getvalue())

    def test_no_tokenizer_closes_pool_once(self):
        self.engine.has_native_tok = False
        with self.assertRaisesRegex(RuntimeError, "Neither native"):
            self.run_main()
        self.pool.close.assert_called_once_with()

    def test_after_bind_failure_closes_socket_and_resources(self):
        address = []
        original = server.ThreadingHTTPServer

        class ObservedServer(original):
            def server_activate(self):
                super().server_activate()
                address.append(self.server_address)

        server.signal.signal.side_effect = ValueError("signal registration failed")
        with patch.object(server, "ThreadingHTTPServer", ObservedServer):
            with self.assertRaisesRegex(ValueError, "signal registration failed"):
                self.run_main()
        self.assertEqual(len(address), 1)
        with socket.socket() as listener:
            listener.bind(address[0])
        self.pool.close.assert_called_once_with()
        self.tok.close.assert_called_once_with()

    def test_normal_shutdown_closes_all_resources(self):
        with patch.object(server.ThreadingHTTPServer, "serve_forever"):
            self.assertEqual(self.run_main(), 0)
        self.pool.close.assert_called_once_with()
        self.tok.close.assert_called_once_with()


class ServerStartupProcessTests(unittest.TestCase):
    @contextlib.contextmanager
    def cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper = Path(tmp) / "fake-engine"
            receipt = Path(tmp) / "shutdown"
            helper.write_text("#!"+sys.executable+"\n"+textwrap.dedent(f"""
                import sys
                from pathlib import Path

                print("@@READY arch=fixture ctx=8 kv=f16 vocab=1 eos=-1 tp=1 slots=1 mtp=0 tok=1 spec=none", flush=True)
                for command in sys.stdin:
                    if command.strip() == "V":
                        print("@@VOCAB 1\\n61", flush=True)
                    elif command.strip() == "Q":
                        Path({str(receipt)!r}).write_text("Q")
                        print("@@BYE", flush=True)
                        break
            """))
            helper.chmod(0o700)
            if os.name == "nt":
                # CreateProcess cannot execute a Python shebang directly.
                helper = helper.with_suffix(".cmd")
                helper.write_text(f'@"{sys.executable}" -u "%~dp0fake-engine"\n')
            yield [sys.executable, str(Path(server.__file__).resolve()),
                   "--engine-bin", str(helper), "--model", "fixture.gguf",
                   "--host", "127.0.0.1"], receipt

    def test_cli_sends_shutdown_to_stdio_worker_when_port_is_occupied(self):
        with self.cli() as (cmd, receipt), socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            result = subprocess.run([*cmd, "--port", str(listener.getsockname()[1])],
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            if os.name == "nt":
                self.assertRegex(result.stderr, r"\[WinError (?:10013|10048)\]")
            else:
                self.assertIn(f"[Errno {errno.EADDRINUSE}]", result.stderr)
            self.assertTrue(receipt.is_file(), "worker did not receive its normal Q shutdown")
            self.assertEqual(receipt.read_text(), "Q")

    @unittest.skipUnless(os.name == "nt", "native Windows physical memory")
    def test_windows_studio_admission_checks_physical_memory_before_spawn(self):
        self.assertGreater(server._windows_mem_available_mib(), 0)
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "studio.json"
            config.write_text(json.dumps({"version": 1, "models": [{
                "id": "fixture", "model_path": "fixture.gguf", "pin": True,
                "host_ram_est_mib": 64, "vram_est_mib": 64,
            }]}))
            err = io.StringIO()
            with (patch.dict(os.environ, ARCANE_STUDIO_TOKEN="fixture-studio-token"),
                  patch.object(server, "_windows_mem_available_mib", return_value=1) as available,
                  patch.object(server, "_studio_engine_options"),
                  patch.object(server, "_studio_spawn_fn") as make_spawn,
                  contextlib.redirect_stderr(err)):
                rc = server.main(["--engine-bin", "fixture", "--studio-config", str(config)])
            self.assertEqual(rc, 1)
            self.assertIn("host RAM", err.getvalue())
            available.assert_called()
            make_spawn.return_value.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows console process groups")
    def test_windows_console_break_runs_normal_shutdown_after_browser_preflight(self):
        import ctypes
        if not ctypes.windll.kernel32.GetConsoleCP():
            self.skipTest("CTRL_BREAK_EVENT requires a shared console")
        origin = "https://socialstream.ninja"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        with self.cli() as (cmd, receipt):
            cmd += ["--port", str(port), "--cors-origins", origin, "--allow-private-network"]
            with subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True,
                                  creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) as child:
                try:
                    deadline = time.monotonic() + 8
                    while True:
                        try:
                            with socket.create_connection(("127.0.0.1", port), timeout=0.15):
                                break
                        except OSError:
                            if child.poll() is not None:
                                self.fail(child.stderr.read())
                            if time.monotonic() >= deadline:
                                self.fail("listener startup timed out")
                            time.sleep(0.03)
                    for site in (origin, "https://example.org"):
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                        with contextlib.closing(conn):
                            conn.request("OPTIONS", "/v1/chat/completions", headers={
                                "Origin": site, "Access-Control-Request-Method": "POST",
                                "Access-Control-Request-Private-Network": "true",
                            })
                            response = conn.getresponse()
                            self.assertEqual(response.status, 204)
                            self.assertEqual(response.getheader("Access-Control-Allow-Origin"),
                                             origin if site == origin else None)
                            self.assertEqual(response.getheader("Access-Control-Allow-Private-Network"),
                                             "true" if site == origin else None)
                    child.send_signal(signal.CTRL_BREAK_EVENT)
                    self.assertEqual(child.wait(timeout=5), 0, "gateway did not handle Ctrl+Break")
                    self.assertEqual(receipt.read_text(), "Q")
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=5)


class EngineHandshakeProcessTests(unittest.TestCase):
    @contextlib.contextmanager
    def launch_fixture(self, body, *, shorten_waits=False):
        original_popen = subprocess.Popen
        children = []
        with tempfile.TemporaryDirectory() as tmp:
            helper = Path(tmp) / "fake-engine"
            receipt = Path(tmp) / "command"
            helper.write_text(
                f"#!{sys.executable}\n"
                "import signal, sys, time\n"
                "from pathlib import Path\n"
                f"receipt = Path({str(receipt)!r})\n"
                + textwrap.dedent(body)
            )
            helper.chmod(0o700)

            def launch(command, **kwargs):
                if os.name == "nt":
                    command = [sys.executable, "-u", *command]
                child = original_popen(command, **kwargs)
                children.append(child)
                if shorten_waits:
                    wait = child.wait

                    def shorter_wait(timeout=None):
                        return wait(timeout=0.15 if timeout is not None else None)

                    child.wait = shorter_wait
                return child

            try:
                with patch.object(server.subprocess, "Popen", side_effect=launch):
                    yield str(helper), receipt, children
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                    child.wait()
                    child.stdin.close()
                    child.stdout.close()

    @staticmethod
    def worker(helper):
        return server.EngineWorker(helper, None, 0, "0", "fixture.gguf", 8192, "f16")

    def assert_closed_and_reaped(self, child, expected=None):
        # Do not poll here: it would reap an exited child for the code under test.
        self.assertIsNotNone(child.returncode)
        if expected is not None:
            self.assertEqual(child.returncode, expected)
        self.assertTrue(child.stdin.closed)
        self.assertTrue(child.stdout.closed)

    def test_bad_ready_field_closes_and_reaps_worker(self):
        body = """
            print("@@READY ctx=bogus", flush=True)
            receipt.write_text(sys.stdin.readline().strip())
        """
        with self.launch_fixture(body) as (helper, receipt, children):
            with self.assertRaisesRegex(ValueError, "bogus"):
                self.worker(helper)
            self.assert_closed_and_reaped(children[0], 0)
            self.assertEqual(receipt.read_text(), "Q")

    def test_exit_before_ready_keeps_error_and_closes_pipes(self):
        with self.launch_fixture("sys.exit(23)\n") as (helper, _, children):
            with self.assertRaisesRegex(RuntimeError, "exited before @@READY"):
                self.worker(helper)
            self.assert_closed_and_reaped(children[0], 23)

    def test_bad_ready_reaps_worker_that_ignores_quit_and_term(self):
        body = """
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            print("@@READY ctx=bogus", flush=True)
            receipt.write_text(sys.stdin.readline().strip())
            time.sleep(30)
        """
        with self.launch_fixture(body, shorten_waits=True) as (helper, receipt, children):
            with self.assertRaisesRegex(ValueError, "bogus"):
                self.worker(helper)
            # Windows terminate() uses TerminateProcess(..., 1), not SIGTERM.
            self.assert_closed_and_reaped(children[0], 1 if os.name == "nt" else -signal.SIGKILL)
            self.assertEqual(receipt.read_text(), "Q")

    def test_interrupted_read_closes_worker_and_preserves_exception(self):
        body = "receipt.write_text(sys.stdin.readline().strip())\n"
        interrupted = KeyboardInterrupt()
        with self.launch_fixture(body) as (helper, receipt, children):
            with patch.object(server.EngineWorker, "_readline_bytes", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt) as failure:
                    self.worker(helper)
            self.assertIs(failure.exception, interrupted)
            self.assert_closed_and_reaped(children[0], 0)
            self.assertEqual(receipt.read_text(), "Q")

    def test_good_readiness_keeps_worker_alive_until_normal_close(self):
        body = """
            print("@@READY arch=inkling2 ctx=128 slots=1 mtp=0 tok=1 spec=none", flush=True)
            receipt.write_text(sys.stdin.readline().strip())
        """
        with self.launch_fixture(body) as (helper, receipt, children):
            eng = self.worker(helper)
            self.assertTrue(eng.ready)
            self.assertEqual((eng.arch, eng.ctx, eng.slots, eng.has_native_tok), ("inkling2", 128, 1, True))
            self.assertIsNone(children[0].returncode)
            eng.close()
            self.assert_closed_and_reaped(children[0], 0)
            self.assertEqual(receipt.read_text(), "Q")

    @unittest.skipUnless(os.name == "posix", "POSIX LD_LIBRARY_PATH and SIGTERM process-group teardown")
    def test_wave_ev_bundled_lib_dir_and_graceful_sigterm_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg"
            bin_dir = pkg / "bin"
            lib_dir = pkg / "lib"
            bin_dir.mkdir(parents=True)
            lib_dir.mkdir(parents=True)
            helper = bin_dir / "arcane"
            receipt = Path(tmp) / "receipt.json"
            helper.write_text("#!" + sys.executable + "\n" + textwrap.dedent(f"""
                import json, os, signal, sys, time
                from pathlib import Path

                events = []
                def _on_term(*_a):
                    events.append("SIGTERM")
                    Path({str(receipt)!r}).write_text(json.dumps({{
                        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
                        "pid": os.getpid(),
                        "pgid": os.getpgid(0),
                        "events": events,
                    }}))
                    sys.exit(143)
                signal.signal(signal.SIGTERM, _on_term)

                print("@@READY arch=fixture ctx=8 kv=f16 vocab=1 eos=-1 tp=1 slots=1 mtp=0 tok=1 spec=none", flush=True)
                for line in sys.stdin:
                    cmd = line.strip()
                    if cmd == "V":
                        print("@@VOCAB 1\\n61", flush=True)
                    elif cmd == "Q":
                        events.append("Q")
                        # Confirm stdin EOF arrives cleanly right after Q\\n without blocking.
                        rem = sys.stdin.read()
                        if rem == "":
                            events.append("EOF")
                        # Brief simulated GPU drain before clean exit 0.
                        time.sleep(0.15)
                        Path({str(receipt)!r}).write_text(json.dumps({{
                            "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
                            "pid": os.getpid(),
                            "pgid": os.getpgid(0),
                            "events": events,
                        }}))
                        print("@@BYE", flush=True)
                        sys.exit(0)
            """))
            helper.chmod(0o700)

            # Unit checks for _prepend_bundled_lib_dir priority, dedup, spaces, missing ../lib, and symlinks (#806).
            env_empty: dict[str, str] = {}
            self.assertTrue(server._prepend_bundled_lib_dir(env_empty, str(helper)))
            self.assertEqual(env_empty["LD_LIBRARY_PATH"], str(lib_dir.resolve()))
            self.assertFalse(server._prepend_bundled_lib_dir(env_empty, str(helper)))
            self.assertEqual(env_empty["LD_LIBRARY_PATH"], str(lib_dir.resolve()))

            # Pre-existing host LD_LIBRARY_PATH with bundled lib trailing MUST move bundled lib to index 0!
            env_trailing = {"LD_LIBRARY_PATH": f"/opt/host/lib{os.pathsep}{lib_dir.resolve()}{os.pathsep}/usr/local/lib"}
            self.assertTrue(server._prepend_bundled_lib_dir(env_trailing, str(helper)))
            self.assertEqual(
                env_trailing["LD_LIBRARY_PATH"],
                os.pathsep.join([str(lib_dir.resolve()), "/opt/host/lib", "/usr/local/lib"]),
            )
            self.assertFalse(server._prepend_bundled_lib_dir(env_trailing, str(helper)))

            # Symlinked compat binary (bin/b70_engine -> arcane) resolves to the same <pkg>/lib.
            sym_bin = bin_dir / "b70_engine"
            sym_bin.symlink_to(helper.name)
            env_sym: dict[str, str] = {}
            self.assertTrue(server._prepend_bundled_lib_dir(env_sym, str(sym_bin)))
            self.assertEqual(env_sym["LD_LIBRARY_PATH"], str(lib_dir.resolve()))

            # Path with spaces works cleanly; missing ../lib is a clean no-op.
            spaced_bin = Path(tmp) / "pkg with spaces" / "bin" / "arcane"
            spaced_lib = Path(tmp) / "pkg with spaces" / "lib"
            spaced_bin.parent.mkdir(parents=True)
            spaced_lib.mkdir(parents=True)
            spaced_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            env_spaced: dict[str, str] = {}
            self.assertTrue(server._prepend_bundled_lib_dir(env_spaced, str(spaced_bin)))
            self.assertEqual(env_spaced["LD_LIBRARY_PATH"], str(spaced_lib.resolve()))

            no_lib_bin = Path(tmp) / "bare" / "bin" / "arcane"
            no_lib_bin.parent.mkdir(parents=True)
            no_lib_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            env_nolib = {"LD_LIBRARY_PATH": "/keep/existing"}
            self.assertFalse(server._prepend_bundled_lib_dir(env_nolib, str(no_lib_bin)))
            self.assertEqual(env_nolib["LD_LIBRARY_PATH"], "/keep/existing")

            # Full universal_server.py --on-card "" launch with LD_LIBRARY_PATH stripped (env -i simulation)
            # followed by process-group SIGTERM: worker must see bundled ../lib, isolate in its own session,
            # receive Q + EOF, drain cleanly, and NEVER receive SIGTERM.
            clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            srv_proc = subprocess.Popen(
                [sys.executable, str(Path(server.__file__).resolve()),
                 "--engine-bin", str(helper), "--on-card", "",
                 "--model", "fixture.gguf", "--host", "127.0.0.1", "--port", str(port)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=clean_env,
                start_new_session=True,
                text=True,
            )
            try:
                import selectors as _sel
                assert srv_proc.stderr is not None
                fd = srv_proc.stderr.fileno()
                os.set_blocking(fd, False)
                buf = ""
                deadline = time.monotonic() + 10.0
                ready = False
                with _sel.DefaultSelector() as sel:
                    sel.register(fd, _sel.EVENT_READ)
                    while time.monotonic() < deadline and srv_proc.poll() is None:
                        remaining = max(0.01, deadline - time.monotonic())
                        if not sel.select(timeout=min(0.25, remaining)):
                            continue
                        try:
                            chunk = os.read(fd, 4096)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            break
                        buf += chunk.decode("utf-8", errors="replace")
                        if "Ready:" in buf:
                            ready = True
                            break
                self.assertTrue(ready, f"server failed to become ready (rc={srv_proc.poll()}): {buf[-300:]}")
                # Send SIGTERM to the entire server process group; EngineWorker's own session shields it
                # so universal_server delivers graceful Q\\n + stdin close + wait instead of abrupt SIGTERM!
                os.killpg(srv_proc.pid, signal.SIGTERM)
                rc = srv_proc.wait(timeout=10)
                self.assertEqual(rc, 0)
            finally:
                if srv_proc.poll() is None:
                    srv_proc.kill()
                    srv_proc.wait(timeout=5)
                if srv_proc.stdout:
                    srv_proc.stdout.close()
                if srv_proc.stderr:
                    srv_proc.stderr.close()

            self.assertTrue(receipt.is_file(), "worker did not write clean shutdown receipt")
            data = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(data["ld_library_path"].split(os.pathsep)[0], str(lib_dir.resolve()))
            self.assertEqual(data["pid"], data["pgid"], "EngineWorker should run in its own POSIX session")
            self.assertEqual(data["events"], ["Q", "EOF"])


if __name__ == "__main__":
    unittest.main()
