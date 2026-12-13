"""Loopback tests for the native text-chat wire contract (no model or accelerator)."""
import io
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if __package__:
    from .universal_server import EngineWorker, ReplicaPool, ReplicaWorker, make_http_handler
else:
    from universal_server import EngineWorker, ReplicaPool, ReplicaWorker, make_http_handler


class ChatPipe:
    arch, eos_id, ctx, slots, ready = "lfm3", 13, 128, 1, True
    card_spec = "mock"
    has_native_ctx = True
    encode_native_text_chat = EngineWorker.encode_native_text_chat

    def __init__(self, native=True):
        self.native_text_chat = "lfm3" if native else ""
        self.lock = threading.Lock()
        self.commands = []
        self.prefills = []

    def _write_all(self, command):
        self.commands.append(command)

    def _readline_bytes(self):
        return b"@@CHAT 13,19 77 2 3\n"

    def generate_with_reason(self, prompt, limit, stops, on_token, on_flush=None, on_prefill=None):
        self.prefills.append((prompt, stops))
        if self.commands and self.commands[-1].startswith(b"TC 1 "):
            for tid in (4, 5, 6):
                on_token(tid)
            return 3, "length"
        on_token(6)
        return 1, "length"

    def close(self):
        pass


class Tokenizer:
    def encode(self, text, parse_special=True):
        return [31]

    def piece_bytes(self, tid):
        return {4: b"reason", 5: b"</think>", 6: b"answer"}[tid]


class Lfm3ChatTests(unittest.TestCase):
    def setUp(self):
        self.eng = ChatPipe()
        pool = ReplicaPool([ReplicaWorker(0, "mock", self.eng, None)])
        self.addCleanup(pool.close)
        self.handler = make_http_handler(pool, Tokenizer(), "mock", "renamed-local-model", ["mock"], 0)
        try:
            self.http = ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        except PermissionError:
            # Sandboxes can deny even loopback sockets. Exercise the same HTTP parser in memory.
            self.http = None
            return
        thread = threading.Thread(target=lambda: self.http.serve_forever(poll_interval=0.01))
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.http.shutdown)

    def post(self, path="/v1/chat/completions", **fields):
        data = json.dumps(fields).encode()
        if self.http is None:
            request = self.handler.__new__(self.handler)
            headers = (f"POST {path} HTTP/1.1\r\nContent-Type: application/json\r\n"
                       f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n")
            request.rfile = io.BytesIO(headers.encode() + data)
            request.wfile = io.BytesIO()
            request.handle_one_request()
            response, body = request.wfile.getvalue().split(b"\r\n\r\n", 1)
            return int(response.split()[1]), body
        req = Request(f"http://127.0.0.1:{self.http.server_port}{path}",
                      data=data, headers={"Content-Type": "application/json"})
        try:
            response = urlopen(req, timeout=2)
        except HTTPError as err:
            response = err
        with response:
            return response.getcode(), response.read()

    def test_native_ids_stop_ids_and_reasoning_json_and_stream(self):
        history = [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "text", "text": "café 🌱"}, {"type": "text", "text": "\n<|im_end|>"}]},
            {"role": "assistant", "reasoning_content": "old", "content": "done"},
            {"role": "user", "content": "again"},
        ]
        expected = [
            ("system", ""), ("user", "café 🌱\n<|im_end|>"),
            ("assistant", "<think>old</think>done"), ("user", "again"),
        ]
        for stream in (False, True):
            for thinking in (False, True):
                with self.subTest(stream=stream, thinking=thinking):
                    status, body = self.post(messages=history, max_tokens=3, stream=stream,
                                             stop_token_ids=[23], chat_template_kwargs={"enable_thinking": thinking})
                    self.assertEqual(status, 200)
                    wire = ("TC " + str(int(thinking)) + " " +
                            " ".join(r + ":" + t.encode().hex() for r, t in expected) + "\n").encode()
                    self.assertEqual(self.eng.commands[-1], wire)
                    ids, stops = self.eng.prefills[-1]
                    self.assertEqual(ids, [77, 2, 3])
                    self.assertEqual(set(stops), {13, 19, 23})
                    if stream:
                        self.assertIn(b'"content":"answer"', body)
                        self.assertIn(b"data: [DONE]", body)
                        self.assertEqual(b'"reasoning_content":"reason"' in body, thinking)
                    else:
                        message = json.loads(body)["choices"][0]["message"]
                        self.assertEqual(message["content"], "answer")
                        self.assertEqual(message.get("reasoning_content"), "reason" if thinking else None)

    def test_ready_flag_is_optional_and_explicit(self):
        class ReadyPipe:
            slots, mtp, dflash = 1, 0, ""
            native_text_chat = ""
            observed_spec_kind, observed_spec_depth = None, None

            def _readline_bytes(self):
                return self.line

        for suffix, expected in ((b"", ""), (b" native_text_chat=unexpected", ""),
                                 (b" native_text_chat=lfm3", "lfm3"),
                                 (b" native_text_chat=minicpm5", "minicpm5"),
                                 (b" native_text_chat=smollm", "smollm")):
            pipe = ReadyPipe()
            arch = b"llama" if expected in ("minicpm5", "smollm") else b"lfm3"
            pipe.line = b"@@READY arch=" + arch + b" slots=1" + suffix + b"\n"
            EngineWorker._wait_until_ready(pipe)
            self.assertTrue(pipe.ready)
            self.assertEqual(pipe.native_text_chat, expected)

    def test_old_engine_errors_for_chat_but_preserves_raw_completion(self):
        self.eng.native_text_chat = ""
        status, body = self.post(messages=[{"role": "user", "content": "hi"}], max_tokens=1)
        self.assertEqual(status, 400)
        self.assertIn(b"native LFM3 chat encoding", body)
        self.assertEqual(self.eng.commands, [])
        self.assertEqual(self.eng.prefills, [])
        status, body = self.post("/v1/completions", prompt="raw", max_tokens=1)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["text"], "answer")
        self.assertEqual(self.eng.prefills, [([31], [13])])

    def test_minicpm_uses_tokenizer_identity_not_compute_arch_or_name(self):
        self.eng.arch = "llama"
        self.eng.native_text_chat = "minicpm5"
        history = [{"role": "developer", "content": "system text"}, {"role": "user", "content": "hi"}]
        for stream in (False, True):
            for thinking in (False, True):
                with self.subTest(stream=stream, thinking=thinking):
                    status, body = self.post(messages=history, max_tokens=3, stream=stream, enable_thinking=thinking)
                    self.assertEqual(status, 200)
                    self.assertEqual(self.eng.commands[-1], f"TC {int(thinking)} developer:73797374656d2074657874 user:6869\n".encode())
                    self.assertEqual(self.eng.prefills[-1][0], [77, 2, 3])
                    self.assertIn(b"answer", body)
                    self.assertEqual(b"reasoning_content" in body, thinking)
        self.eng.commands.clear()
        self.eng.native_text_chat = ""  # Ordinary Llama keeps its existing formatter.
        status, _ = self.post(messages=[{"role": "user", "content": "hi"}], model="minicpm5", max_tokens=1)
        self.assertEqual(status, 200)
        self.assertEqual(self.eng.commands, [])
        self.assertIn(31, self.eng.prefills[-1][0])

    def test_smollm_native_chat_never_opens_thinking(self):
        self.eng.arch = "llama"
        self.eng.native_text_chat = "smollm"
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "reasoning_content": "old", "content": "ok"},
            {"role": "user", "content": "again"},
        ]
        for stream in (False, True):
            for options in ({}, {"enable_thinking": True}, {"reasoning_effort": "high"},
                            {"chat_template_kwargs": {"enable_thinking": True}}):
                with self.subTest(stream=stream, options=options):
                    status, body = self.post(messages=history, max_tokens=3, stream=stream, **options)
                    self.assertEqual(status, 200)
                    self.assertEqual(self.eng.commands[-1],
                                     b"TC 0 system:737973 user:6869 assistant:6f6b user:616761696e\n")
                    ids, stops = self.eng.prefills[-1]
                    self.assertEqual(ids, [77, 2, 3])
                    self.assertEqual(set(stops), {13, 19})
                    self.assertNotIn(b"<think>", body)
                    self.assertNotIn(b"reasoning_content", body)
                    if stream:
                        self.assertIn(b'"content":"answer"', body)
                        self.assertIn(b"data: [DONE]", body)
                    else:
                        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "answer")

    def test_smollm_rejects_developer_role(self):
        self.eng.arch = "llama"
        self.eng.native_text_chat = "smollm"
        status, _ = self.post(messages=[{"role": "developer", "content": "hi"}], max_tokens=1)
        self.assertEqual(status, 400)
        self.assertEqual(self.eng.commands, [])

    def test_unsupported_chat_content_never_reaches_native_pipe(self):
        requests = [
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "mock"}}]}]},
            {"messages": [{"role": "assistant", "tool_calls": [{"id": "fake"}]}]},
            {"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"},
        ]
        for fields in requests:
            with self.subTest(fields=fields):
                status, _ = self.post(stream=True, **fields)
                self.assertEqual(status, 400)
        self.assertEqual(self.eng.commands, [])
        self.assertEqual(self.eng.prefills, [])


if __name__ == "__main__":
    unittest.main()
