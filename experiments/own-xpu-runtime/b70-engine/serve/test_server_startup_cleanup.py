"""Exercise startup cleanup via the CLI with a fake replica and real bind."""
import contextlib
import errno
import io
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
            spec_kind="none", wire="f32", mode="lossless", kv="f16", slots=1,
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


if __name__ == "__main__":
    unittest.main()
