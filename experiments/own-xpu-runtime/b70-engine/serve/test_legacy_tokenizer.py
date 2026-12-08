"""Use real disposable stdio children for legacy tokenizer lifecycle checks."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from universal_server import TokHelper


CHILD = r"""
import signal
import sys
mode = sys.argv[1]
if mode == "ignore-term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
assert sys.stdin.readline() == "V\n"
if mode == "valid":
    print("N 3\n41\n\nc3a9", flush=True)
    if sys.stdin.readline() == "T c3a9\n":
        print("I 2", flush=True)
elif mode == "valid-v":
    print("V 1\n41", flush=True)
elif mode == "short":
    print("N 2\n41", flush=True)
    sys.exit(0)
elif mode == "header":
    print("unexpected 1", flush=True)
elif mode == "count":
    print("N invalid", flush=True)
elif mode == "hex":
    print("N 1\nxyz", flush=True)
else:
    print("unexpected 1", flush=True)
sys.stdin.read()
"""


@unittest.skipUnless(os.name == "posix", "requires POSIX subprocess signals")
class LegacyTokenizerTest(unittest.TestCase):
    def invoke(self, mode, check):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "fake_tokhelper.py"
            script.write_text(CHILD, encoding="utf-8")
            processes = []
            popen = subprocess.Popen

            def launch(_argv, **kwargs):
                proc = popen([sys.executable, str(script), mode], **kwargs)
                processes.append(proc)
                return proc

            with patch("universal_server.subprocess.Popen", side_effect=launch):
                try:
                    check(processes)
                finally:
                    for proc in processes:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=2)
                        proc.stdin.close()
                        proc.stdout.close()

    def assert_closed(self, proc):
        # Do not poll before checking returncode: poll would reap a child
        # even if TokHelper failed to do so.
        self.assertIsNotNone(proc.returncode)
        self.assertTrue(proc.stdin.closed and proc.stdout.closed)

    def test_invalid_handshake_reaps_child(self):
        for mode, error, message in (
            ("header", RuntimeError, "failed to initialize"),
            ("count", ValueError, "invalid literal"),
            ("hex", ValueError, "non-hexadecimal"),
        ):
            with self.subTest(mode=mode):
                def check(processes):
                    with self.assertRaisesRegex(error, message):
                        TokHelper("fake", "synthetic.gguf")
                    self.assert_closed(processes[0])
                self.invoke(mode, check)

    def test_truncated_vocabulary_is_not_an_empty_piece(self):
        def check(processes):
            with self.assertRaisesRegex(RuntimeError, "ended before piece 1 of 2"):
                TokHelper("fake", "synthetic.gguf")
            self.assert_closed(processes[0])
        self.invoke("short", check)

    def test_valid_vocabulary_blank_piece_and_unicode_encode(self):
        def check(processes):
            helper = TokHelper("fake", "synthetic.gguf")
            self.assertEqual(helper.pieces, [b"A", b"", "é".encode()])
            self.assertEqual(helper.encode("é"), [2])
            helper.close()
            helper.close()
            self.assert_closed(processes[0])
        self.invoke("valid", check)

    def test_legacy_v_header_is_still_accepted(self):
        def check(processes):
            helper = TokHelper("fake", "synthetic.gguf")
            self.assertEqual(helper.pieces, [b"A"])
            helper.close()
            self.assert_closed(processes[0])
        self.invoke("valid-v", check)

    def test_term_ignoring_child_is_killed_and_reaped(self):
        def check(processes):
            with self.assertRaisesRegex(RuntimeError, "failed to initialize"):
                TokHelper("fake", "synthetic.gguf")
            self.assert_closed(processes[0])
            self.assertEqual(processes[0].returncode, -signal.SIGKILL)
        self.invoke("ignore-term", check)


if __name__ == "__main__":
    unittest.main()
