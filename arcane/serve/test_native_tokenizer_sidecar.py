"""Offline integration of Wave-15L HTTP and the real CPU tokenizer subprocess."""
import concurrent.futures
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import universal_server as server
from test_wave15l_serving import NativePipe, chat, make_request, native_tokenizer, run
from test_worker_capabilities import worker_with_handshake

HERE = Path(__file__).resolve().parent
VOCAB = [bytes([i]) for i in range(256)] + [b"ab", b"<|control|>"]


class SidecarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.name != "posix":
            raise unittest.SkipTest("nonblocking Unix pipes required")
        cxx = os.environ.get("CXX", "c++")
        if not shutil.which(cxx):
            raise unittest.SkipTest("no host C++ compiler")
        td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(td.cleanup)
        cls.base = Path(td.name)
        cls.model = cls.base / "model.gguf"
        cls.binary = cls.base / "arcane-tokenizer"
        pipe_tests = runpy.run_path(str(HERE.parent / "tests" / "test_tokenizer_pipe.py"))
        pipe_tests["tiny_gguf"](cls.model)
        subprocess.run(pipe_tests["compile_command"](cxx, cls.binary), check=True, timeout=120)

    def sidecar(self, binary=None, timeout=15):
        helper = server.NativeTokenizerSidecar(str(binary or self.binary), str(self.model), VOCAB, timeout=timeout)
        self.addCleanup(helper.close)
        return helper

    def test_exact_special_flags_and_utf8_across_parallel_batches(self):
        helper = self.sidecar()
        lines = [("ab<|control|>", True), ("ab<|control|>", False), ("漢🙂", False)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            replies = list(pool.map(lambda _: helper.encode_texts(lines), range(48)))
        expected = [[256, 257], [256, *b"<|control|>"], list("漢🙂".encode())]
        self.assertEqual(replies, [expected] * 48)
        self.assertTrue(helper.active)

    def test_vocabulary_mismatch_reaps_child(self):
        real = subprocess.Popen
        children = []

        def spawn(*args, **kwargs):
            child = real(*args, **kwargs)
            children.append(child)
            return child

        with patch.object(server.subprocess, "Popen", side_effect=spawn):
            with self.assertRaisesRegex(ValueError, "vocabulary piece"):
                server.NativeTokenizerSidecar(str(self.binary), str(self.model), VOCAB[:-1] + [b"other"])
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())

    def test_http_prompt_prepares_without_waiting_for_its_busy_decode_worker(self):
        gate = threading.Event()
        worker = NativePipe(gate=gate)
        tok = native_tokenizer(worker)
        tok.pieces = VOCAB
        tok.cpu_helper = self.sidecar()
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        handler = server.make_http_handler(pool, tok, "native", "m", ["0"], 0)
        prepared = threading.Event()
        real_generate = worker.generate_with_reason
        ids_seen = []

        def generate(ids, *args, **kwargs):
            ids_seen.append(ids)
            if len(ids_seen) == 2:
                prepared.set()
            return real_generate(ids, *args, **kwargs)

        worker.generate_with_reason = generate
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            try:
                first = ex.submit(run, make_request(handler, "/v1/completions", {"prompt": "first", "max_tokens": 1}))
                self.assertTrue(worker.in_decode.wait(2))
                second = ex.submit(run, make_request(handler, "/v1/chat/completions",
                                  {"messages": chat("second " + "界" * 130), "max_tokens": 1}))
                self.assertTrue(prepared.wait(2))
                self.assertTrue(worker.lock.locked())
                self.assertFalse(any(cmd.startswith(("E ", "E0 ")) for cmd in worker.commands))
            finally:
                gate.set()
            self.assertEqual(first.result(timeout=2)[0], 200)
            self.assertEqual(second.result(timeout=2)[0], 200)
        self.assertEqual(ids_seen[0], list(b"first"))

    def test_health_does_not_wait_for_cpu_tokenization(self):
        helper = self.sidecar()
        worker = worker_with_handshake()
        tok = native_tokenizer(worker)
        tok.cpu_helper = helper
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        handler = server.make_http_handler(pool, tok, "native", "m", ["0"], 0)

        def health():
            req = make_request(handler, "/health", {})
            req.do_GET()
            self.assertEqual(req.send_response.call_args.args[0], 200)
            return json.loads(req.wfile.getvalue())

        entered, release = threading.Event(), threading.Event()
        real_readline = helper._readline

        def gated_readline(*args):
            entered.set()
            if not release.wait(5):
                raise AssertionError("test did not release tokenizer read")
            return real_readline(*args)

        with (patch.object(helper, "_readline", side_effect=gated_readline),
              concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex):
            encode = ex.submit(helper.encode_texts, [("cat", False)])
            try:
                self.assertTrue(entered.wait(2))
                snapshot = ex.submit(health).result(timeout=1)
                self.assertEqual(snapshot["tokenizer"], "native-cpu")
                self.assertFalse(encode.done())
            finally:
                release.set()
            self.assertEqual(encode.result(timeout=2), [list(b"cat")])

        child = helper.proc
        child.terminate()
        child.wait(timeout=2)
        self.assertEqual(health()["tokenizer"], "native")
        self.assertIsNone(helper.encode_texts([("next", False)]))
        self.assertTrue(child.stdin.closed)
        self.assertTrue(child.stdout.closed)

    def fault_fixture(self, kind):
        f = self.base / ("fixture-" + kind)
        f.write_text(f"#!{sys.executable}\n" + """import sys, time
def say(s): print(s, flush=True)
say('@@READY tokenizer')
assert input() == 'V'
say('@@VOCAB 258')
for i in range(256): say(bytes([i]).hex())
say(b'ab'.hex())
say(b'<|control|>'.hex())
input()
say('@@IDS 7')
input()
""" + ("time.sleep(8)\n" if kind == "stall" else "sys.stdout.write('@@IDS 4'); sys.stdout.flush()\n"))
        f.chmod(0o700)
        return f

    def test_recompute_whole_batch_after_timeout_or_eof(self):
        for kind in ("stall", "eof"):
            with self.subTest(kind=kind):
                helper = self.sidecar(self.fault_fixture(kind), timeout=0.75)
                child = helper.proc
                worker = NativePipe()
                tok = native_tokenizer(worker)
                tok.cpu_helper = helper
                t0 = time.monotonic()
                self.assertEqual(tok.encode_many([("cat", True), ("dog", False)], worker),
                                 [list(b"cat"), list(b"dog")])
                self.assertLess(time.monotonic() - t0, 3)
                self.assertEqual(worker.commands, ["E 636174", "E0 646f67"])
                self.assertFalse(tok.on_cpu_helper)
                self.assertIsNotNone(child.poll())
                self.assertEqual(tok.encode("next", worker=worker), list(b"next"))
                self.assertTrue(worker.commands[-1].startswith("E "))


if __name__ == "__main__":
    unittest.main()
