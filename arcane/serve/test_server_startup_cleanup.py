"""Exercise startup cleanup via the CLI with a fake replica and real bind."""
import contextlib
import errno
import io
import signal
import socket
import subprocess
import sys
import textwrap
import tempfile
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
    def test_cli_sends_shutdown_to_stdio_worker_when_port_is_occupied(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as listener:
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
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            result = subprocess.run([
                sys.executable, str(Path(server.__file__).resolve()),
                "--engine-bin", str(helper), "--model", "fixture.gguf",
                "--host", "127.0.0.1", "--port", str(listener.getsockname()[1]),
            ], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f"[Errno {errno.EADDRINUSE}]", result.stderr)
            self.assertTrue(receipt.is_file(), "worker did not receive its normal Q shutdown")
            self.assertEqual(receipt.read_text(), "Q")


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

            def launch(*args, **kwargs):
                child = original_popen(*args, **kwargs)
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
            self.assert_closed_and_reaped(children[0], -signal.SIGKILL)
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


if __name__ == "__main__":
    unittest.main()
