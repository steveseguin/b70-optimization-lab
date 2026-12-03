"""Check the universal server's OpenAI finish reason without a GPU."""
import http.client
import io
import json
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import universal_server as server


class TestFinishReason(unittest.TestCase):
    def check_reply(self, stream, native_output, expected):
        class Tokenizer:
            def encode(self, text):
                return [11]

            def piece_bytes(self, token):
                return b"hello"

            def close(self):
                pass

        replies = io.StringIO("@@READY arch=qwen35 eos=99\n@@OK\n@@FED 1 7 0.1\n" + native_output)
        process = SimpleNamespace(stdin=io.StringIO(), stdout=replies, poll=lambda: 0)
        ready = threading.Event()
        instances = []
        failures = []

        def new_server(host, handler):
            httpd = original_server(host, handler)
            instances.append(httpd)
            ready.set()
            return httpd

        def run():
            try:
                server.main()
            except Exception as exc:
                failures.append(exc)
                ready.set()

        args = ["universal_server.py", "--engine-bin", "fake", "--tokhelper", "fake",
                "--model", "fake", "--port", "0"]
        original_server = server.ThreadingHTTPServer
        with (patch.object(sys, "argv", args),
              patch.object(server.subprocess, "Popen", return_value=process),
              patch.object(server, "TokHelper", return_value=Tokenizer()),
              patch.object(server, "ThreadingHTTPServer", side_effect=new_server),
              patch.object(server.signal, "signal")):
            thread = threading.Thread(target=run)
            thread.start()
            try:
                self.assertTrue(ready.wait(3))
                if failures:
                    raise failures[0]
                conn = http.client.HTTPConnection("127.0.0.1", instances[0].server_port, timeout=3)
                try:
                    body = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                       "max_tokens": 1, "stream": stream})
                    conn.request("POST", "/v1/chat/completions", body)
                    with conn.getresponse() as response:
                        self.assertEqual(response.status, 200)
                        wire = response.read().decode()
                finally:
                    conn.close()
            finally:
                if instances:
                    instances[0].shutdown()
                thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertEqual(failures, [])
        if stream:
            events = [line.removeprefix("data: ") for line in wire.splitlines() if line.startswith("data: ")]
            self.assertEqual(events[-1], "[DONE]")
            result = json.loads(events[-2])
            if expected == "length":
                self.assertEqual(json.loads(events[0])["choices"][0]["delta"]["content"], "hello")
        else:
            result = json.loads(wire)
            self.assertEqual(result["usage"]["completion_tokens"], int(expected == "length"))
            self.assertEqual(result["choices"][0]["message"]["content"], "hello" if expected == "length" else "")
        self.assertEqual(result["choices"][0]["finish_reason"], expected)

    def test_token_limit(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.check_reply(stream, "@@TOK 7\n@@DONE 1 0.1\n", "length")

    def test_explicit_stop(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.check_reply(stream, "@@EOS 99\n@@DONE 0 0.1\n", "stop")


if __name__ == "__main__":
    unittest.main()
