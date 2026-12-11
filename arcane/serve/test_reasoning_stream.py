"""Loopback HTTP regression for the boundaries between reasoning and answer deltas."""
import http.client
import json
import threading
import unittest
from types import SimpleNamespace

import universal_server as server


class StubEngine:
    arch = "qwen4exp"
    eos_id = -1
    tokens = ()

    def generate_with_reason(self, prompt_ids, max_tokens, stop_ids, on_token,
                             cancel_event=None, on_flush=None, on_prefill=None):
        for tid in range(len(self.tokens)):
            on_token(tid)
            if on_flush is not None:
                on_flush()
        return len(self.tokens), "length"


class StubTokenizer:
    def __init__(self, pieces, fast):
        self.pieces = pieces
        if fast:
            self.piece_json_bytes = []
            for p in pieces:
                try:
                    self.piece_json_bytes.append(json.dumps(p.decode(), ensure_ascii=False).encode())
                except UnicodeDecodeError:
                    self.piece_json_bytes.append(None)

    def encode(self, text, parse_special=True, worker=None):
        return [101, 102]

    def piece_bytes(self, tid):
        return self.pieces[tid]


class ReasoningStreamTest(unittest.TestCase):
    def read_pair(self, pieces, fast, effort="high", endpoint="/v1/chat/completions"):
        eng = StubEngine()
        eng.tokens = pieces
        pool = server.ReplicaPool([server.ReplicaWorker(index=0, engine=eng, scheduler=None, card_spec="0")])
        handler = server.make_http_handler(pool, StubTokenizer(pieces, fast), "mock", "qwen4-test", ["0"], 0)
        with server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
            thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                out = []
                for stream in (False, True):
                    req = {"messages": [{"role": "user", "content": "test"}], "prompt": "test",
                           "reasoning_effort": effort, "stream": stream,
                           "stream_options": {"include_usage": True}}
                    conn = http.client.HTTPConnection(*httpd.server_address, timeout=2)
                    try:
                        conn.request("POST", endpoint, json.dumps(req), {"Content-Type": "application/json"})
                        resp = conn.getresponse()
                        raw = resp.read().decode()
                        self.assertEqual(resp.status, 200, raw)
                        out.append(raw)
                    finally:
                        conn.close()
            finally:
                httpd.shutdown()
                thread.join()
        plain = json.loads(out[0])
        events = [line[6:] for line in out[1].splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        frames = list(map(json.loads, events[:-1]))
        self.assertEqual(frames[-1]["usage"], plain["usage"])
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "length")
        chat = endpoint == "/v1/chat/completions"
        message = plain["choices"][0]["message"] if chat else plain["choices"][0]
        fields = ("reasoning_content", "content") if chat else ("text",)
        for name in fields:
            got = "".join((f["choices"][0]["delta"] if chat else f["choices"][0]).get(name, "")
                          for f in frames)
            self.assertEqual(got, message.get(name, ""), msg=(pieces, fast, effort, name))
        return message

    def test_reasoning_answer_boundary(self):
        cases = (
            ((b"plan</think>\n\nAnswer\n",), "plan", "Answer\n"),
            ((b"plan</think>", b"\n", b"\nAnswer", b"\n"), "plan", "Answer\n"),
            ((b"plan</th", b"ink>\n", b"\n", b"\xf0\x9f", b"\x98\x80", b"\n"), "plan", "😀\n"),
            ((b"plan</think>", b"\n", b"  Answer", b"\n"), "plan", "  Answer\n"),
            ((b"plan</think>", b"\n", b"\n"), "plan", ""),
            ((b"plan", b"\n", b"still thinking"), "plan\nstill thinking", ""),
        )
        for fast in (False, True):
            for pieces, reasoning, answer in cases:
                with self.subTest(fast=fast, pieces=pieces):
                    message = self.read_pair(pieces, fast)
                    self.assertEqual((message["reasoning_content"], message["content"]), (reasoning, answer))

    def test_plain_output_keeps_leading_newlines(self):
        for fast in (False, True):
            self.assertEqual(self.read_pair((b"\n", b"Answer\n"), fast, effort="off")["content"], "\nAnswer\n")
            self.assertEqual(self.read_pair((b"\n", b"Answer\n"), fast, endpoint="/v1/completions")["text"], "\nAnswer\n")


if __name__ == "__main__":
    unittest.main()
