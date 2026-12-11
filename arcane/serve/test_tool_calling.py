"""OpenAI function calls through the real HTTP handler and an in-memory engine."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import universal_server as server
from test_worker_capabilities import worker_with_handshake


TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
         for n in ("weather", "clock")]
QUESTION = [{"role": "user", "content": "Weather and time in Montréal?"}]
ARGS = {"city": "Montréal"}


class Tokenizer:
    """UTF-8 bytes as tokens, plus a distinct ID for each structural marker."""
    def __init__(self):
        self.special = {}
        self.piece_json_bytes = [json.dumps(chr(i)).encode() if i < 128 else None for i in range(256)]

    def encode(self, text, parse_special=True):
        if parse_special and text.startswith(("<", "[")) and text.endswith((">", "]")):
            return [self.special.setdefault(text, 256 + len(self.special))]
        return list(text.encode())

    def piece_bytes(self, tid):
        return bytes([tid]) if tid < 256 else b""


class ToolCallingTest(unittest.TestCase):
    def test_startup_derives_health_from_model_metadata(self):
        engine = worker_with_handshake()
        engine.has_native_tok = True
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", engine, None)])
        health = {}

        def listener(_address, handler_type):
            handler = handler_type.__new__(handler_type)
            handler.path, handler._json = "/health", lambda status, obj: health.update(obj)
            handler.do_GET()
            return Mock()

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tokenizer_config.json").write_text(json.dumps({"chat_template": "[TOOL_CALLS]"}))
            with (patch.object(server, "_spawn_replicas", return_value=pool),
                  patch.object(server, "NativeEngineTokenizer", return_value=Mock()),
                  patch.object(server, "ThreadingHTTPServer", side_effect=listener),
                  patch.object(server.signal, "signal"), patch.object(pool, "close")):
                self.assertEqual(server.main(["--model", tmp, "--engine-bin", "fixture"]), 0)
            self.assertEqual(health["tool_dialect"], "mistral_deepseek")
            self.assertEqual(health["tokenizer"], "native")

    def start(self, template="", dialect="auto", arch="qwen3"):
        engine = worker_with_handshake(b"@@CAP sampling=0 vision=0\n")
        engine.arch = arch
        engine.eos_id = -1
        engine.native_text_chat = ""
        tok = Tokenizer()
        self.engine = engine
        self.output = b""
        self.prompts = []

        def generate(ids, limit, stops, on_token, on_flush=None, on_prefill=None, **kw):
            special = {tid: key for key, tid in tok.special.items()}
            self.prompts.append(b"".join(special[i].encode() if i in special else bytes([i]) for i in ids).decode())
            for tid in self.output:
                on_token(tid)
                if on_flush:
                    on_flush()
            return len(self.output), "stop"

        engine.generate_with_reason = generate
        pool = server.ReplicaPool([server.ReplicaWorker(0, "mock", engine, None)])
        handler = server.make_http_handler(pool, tok, "mock", "renamed", ["mock"], 0,
                                           tool_dialect=dialect, chat_template=template)
        self.http = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.http.shutdown)
        return tok

    def request(self, payload=None):
        conn = http.client.HTTPConnection(*self.http.server_address, timeout=5)
        try:
            if payload is None:
                conn.request("GET", "/health")
            else:
                conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                             {"Content-Type": "application/json"})
            response = conn.getresponse()
            body = response.read().decode()
            if response.headers["Content-Type"] == "text/event-stream":
                lines = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
                self.assertEqual(lines.pop(), "[DONE]")
                return response.status, [json.loads(line)["choices"][0] for line in lines]
            return response.status, json.loads(body)
        finally:
            conn.close()

    def test_health_and_fail_closed(self):
        for dialect in ("auto", "off"):
            with self.subTest(dialect=dialect):
                self.start("unrecognized", dialect)
                self.assertEqual(self.request()[1]["tool_dialect"], "none" if dialect == "auto" else "off")
                status, error = self.request({"tools": TOOLS, "messages": QUESTION, "stream": True})
                self.assertEqual(status, 400)
                self.assertIn("--tool-dialect generic_json", error["error"]["message"])
                self.assertEqual(self.prompts, [])

    def test_generic_override(self):
        parser = server.build_arg_parser()
        args = parser.parse_args(["--engine-bin", "fixture", "--model", "foo", "--tool-dialect", "generic_json"])
        self.start("unknown", args.tool_dialect)
        self.assertEqual(self.request()[1]["tool_dialect"], "generic_json")
        self.output = json.dumps({"name": "weather", "arguments": ARGS}).encode()
        status, reply = self.request({"tools": TOOLS, "messages": QUESTION, "tool_choice": "required"})
        self.assertEqual(status, 200, reply)
        choice = reply["choices"][0]
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), ARGS)
        self.assertIn("Call at least one", self.prompts[-1])

    def test_multiple_calls_with_prose_and_parallel_results(self):
        self.start("{{ tools }} <tool_call>")
        self.assertEqual(self.request()[1]["tool_dialect"], "chatml_qwen")
        blocks = "".join("<tool_call>\n" + json.dumps({"name": name, "arguments": ARGS}) +
                         "\n</tool_call>" for name in ("weather", "clock"))
        self.output = ("Checking…" + blocks + " done").encode()
        req = {"messages": QUESTION, "tools": TOOLS}
        status, reply = self.request(req)
        self.assertEqual(status, 200, reply)
        choice = reply["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        msg = choice["message"]
        self.assertEqual(msg["content"], "Checking… done")
        calls = msg["tool_calls"]
        self.assertEqual(len({c["id"] for c in calls}), 2)
        self.assertNotIn("index", calls[0])
        for name, call in zip(("weather", "clock"), calls):
            self.assertRegex(call["id"], r"^call_[0-9a-f]+$")
            self.assertEqual(call["type"], "function")
            self.assertEqual(call["function"]["name"], name)
            self.assertEqual(json.loads(call["function"]["arguments"]), ARGS)

        status, stream = self.request({**req, "stream": True})
        self.assertEqual(status, 200)
        deltas = [f["delta"] for f in stream]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Checking… done")
        streamed = [c for d in deltas for c in d.get("tool_calls", [])]
        self.assertEqual([c["index"] for c in streamed], [0, 1])
        self.assertEqual([c["function"] for c in streamed], [c["function"] for c in calls])
        self.assertEqual(stream[-1]["finish_reason"], "tool_calls")

        self.output = b"All done"
        history = [*QUESTION, msg, {"role": "tool", "tool_call_id": calls[1]["id"], "content": "12:34"},
                   {"role": "tool", "tool_call_id": calls[0]["id"], "content": "sunny"}]
        status, reply = self.request({"messages": history, "tools": TOOLS, "tool_choice": "none"})
        self.assertEqual(status, 200, reply)
        self.assertEqual(reply["choices"][0]["message"]["content"], "All done")
        prompt = self.prompts[-1]
        for value in ("<tool_call>", "weather", "clock", "sunny", "12:34", "Answer directly",
                      calls[0]["id"], calls[1]["id"]):
            self.assertIn(value, prompt)

    def test_special_marker_ids_and_malformed_stream(self):
        tok = self.start("<tool_call>")
        open_id, = tok.encode("<tool_call>")
        shut_id, = tok.encode("</tool_call>")
        self.output = [open_id, *b'{"name":"clock","arguments":{}}', shut_id]
        req = {"messages": QUESTION, "tools": TOOLS, "stream": True}
        status, frames = self.request(req)
        self.assertEqual(status, 200, frames)
        self.assertEqual(frames[-1]["finish_reason"], "tool_calls")
        self.assertEqual(frames[0]["delta"]["tool_calls"][0]["function"]["name"], "clock")

        for invalid in (b"<tool_call>{nope}</tool_call> ok", b"prefix <tool_call>{"):
            self.output = invalid
            for stream in (False, True):
                status, reply = self.request({**req, "stream": stream})
                self.assertEqual(status, 200, reply)
                if stream:
                    self.assertEqual(reply[-1]["finish_reason"], "stop")
                    self.assertEqual("".join(d["delta"].get("content", "") for d in reply), invalid.decode())
                else:
                    self.assertEqual(reply["choices"][0]["message"]["content"], invalid.decode())

    def test_named_choice_and_bad_definitions(self):
        self.start("<tool_call>")
        status, _ = self.request({"messages": QUESTION, "tools": TOOLS, "tool_choice": TOOLS[1]})
        self.assertEqual(status, 200)
        self.assertIn("Call the function clock.", self.prompts[-1])
        self.assertIn('Function call format:\n<tool_call>{"name":"clock"', self.prompts[-1])
        for fields in ({"tools": [{}]}, {"tools": TOOLS, "tool_choice": "invalid"},
                       {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "missing"}}},
                       {"tools": TOOLS, "messages": [{"role": "assistant", "tool_calls": [
                           {"type": "function", "function": {"name": "clock", "arguments": "{"}}]}]}):
            status, err = self.request({"messages": QUESTION, **fields})
            self.assertEqual(status, 400, err)
        self.assertEqual(len(self.prompts), 1)

    def test_native_dialect_history_round_trip(self):
        cases = [
            ("inkling2", "<|content_invoke_tool_json|>",
             '<|message_model|>clock<|content_invoke_tool_json|>{"name":"clock","args":{}}<|end_message|>',
             "<|message_tool|>clock<|content_text|>"),
            ("gemma4", "<|tool_call>", "<|tool_call>call:clock{}<tool_call|>",
             "<|tool_response>response:clock"),
            ("lfm3", "<|tool_call_start|>", "<|tool_call_start|>[clock()]<|tool_call_end|>",
             "<|tool_response_start|>"),
            ("mistral", "[TOOL_CALLS]", '[TOOL_CALLS][{"name":"clock","arguments":{}}]', "[TOOL_RESULTS]"),
            ("deepseek", "<｜tool▁call▁begin｜>",
             "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>clock\n```json\n{}\n```"
             "<｜tool▁call▁end｜><｜tool▁calls▁end｜>", "<｜tool▁output▁begin｜>"),
        ]
        for arch, template, output, result_marker in cases:
            with self.subTest(arch=arch):
                self.start(template, arch=arch)
                if arch == "lfm3":
                    self.engine.native_text_chat = arch
                    def encode_native(messages, thinking):
                        return list("".join(m["content"] for m in messages).encode()), []
                    self.engine.encode_native_text_chat = encode_native
                self.output = output.encode()
                req = {"messages": QUESTION, "tools": TOOLS, "enable_thinking": False}
                status, reply = self.request(req)
                self.assertEqual(status, 200, reply)
                msg = reply["choices"][0]["message"]
                self.assertIsNone(msg["content"])
                call, = msg["tool_calls"]
                self.assertEqual(call["function"]["name"], "clock")
                status, frames = self.request({**req, "stream": True})
                self.assertEqual(status, 200, frames)
                self.assertEqual(frames[-1]["finish_reason"], "tool_calls")
                self.assertFalse(any(frame["delta"].get("content") for frame in frames))
                self.output = b"OK"
                status, reply = self.request({**req, "messages": [*QUESTION, msg,
                    {"role": "tool", "tool_call_id": call["id"], "content": "14:30"}]})
                self.assertEqual(status, 200, reply)
                self.assertIn(result_marker, self.prompts[-1])
                self.assertIn("14:30", self.prompts[-1])
                self.assertNotIn("ARCANEMARK", self.prompts[-1])


if __name__ == "__main__":
    unittest.main()
