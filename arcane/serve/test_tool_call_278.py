"""Offline parser and request translation checks for Qwen tool calls (#278)."""
import json
import unittest

import universal_server as server

TEMPLATE = "{% if tools %}<tool_call>{% endif %}<|im_start|>"
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}}}
TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": SCHEMA}}]
PAIR = "<tool_call></tool_call>"
TAG = "<function=lookup><parameter=city>東京</parameter><parameter=n>2</parameter></function>"
ARGS = {"city": "東京", "n": 2}
QUOTED = {"city": 'a"\\</tool_call> / </function> b', "n": 7}
WITH_JSON = "<function=lookup>" + json.dumps(QUOTED) + "</function>"
FORMS = (
    ("<tool_call>" + TAG + "</tool_call>", ARGS),
    ("<tool_call>\r\n  <function= lookup >\n<parameter= city >\r\n東京\r\n</parameter>"
     "\n<parameter=\tn>2</parameter></function>\n</tool_call>", ARGS),
    (PAIR + "\n" + TAG, ARGS),
    ("<tool_call>" + WITH_JSON + "</tool_call>", QUOTED),
)


def chunks(text):
    yield [text]
    yield list(text)
    for cut in range(1, len(text)):
        yield [text[:cut], text[cut:]]


class Parser278(unittest.TestCase):
    def check(self, text, expected, prose="", *, reason="stop", rejected=0, filtered=0, parallel=True):
        for pieces in chunks(text):
            parser = server.ToolCallParser("chatml_qwen", TEMPLATE, TOOLS, parallel_tool_calls=parallel)
            events = [event for piece in pieces for event in parser.feed(piece)]
            events.extend(parser.finish(reason))
            calls = [c for ev in events for c in ev.get("tool_calls", [])]
            content = "".join(ev.get("content", "") for ev in events)
            actual = [(c["index"], c["function"]["name"], json.loads(c["function"]["arguments"]))
                      for c in calls]
            want = [(i, "lookup", args) for i, args in enumerate(expected)]
            self.assertEqual((content, actual, parser.rejected, parser.filtered),
                             (prose, want, rejected, filtered), repr(pieces))
            self.assertEqual(bool(parser.warning()), bool(rejected or filtered))
            self.assertEqual(len(set(c["id"] for c in calls)), len(expected))
            for call in calls:
                self.assertEqual(call["type"], "function")
                self.assertRegex(call["id"], r"^call_[0-9a-f]{32}$")

    def test_nametag_after_marker(self):
        self.assertEqual(server.detect_tool_dialect(TEMPLATE), "chatml_qwen")
        for text, args in FORMS:
            with self.subTest(text=text):
                self.check("before" + text + "after", [args], "beforeafter")

    def test_marker_open_close_function_eq(self):
        for pair in (PAIR, "<tool_call>\r\n </tool_call>\t"):
            self.check(pair + TAG + "</tool_call>", [ARGS])
            self.check(pair + WITH_JSON, [QUOTED])
        self.check("<tool_call><tool_call>" + TAG + "</tool_call></tool_call>", [ARGS])

    def test_mixed_hermes_and_nametag(self):
        hermes = json.dumps({"name": "lookup", "arguments": QUOTED})
        self.check("<tool_call>" + TAG + hermes + WITH_JSON + "</tool_call>", [ARGS, QUOTED, QUOTED])
        self.check("<tool_call>" + hermes + TAG + "</tool_call>" + PAIR + TAG, [QUOTED, ARGS, ARGS])
        self.check("<tool_call>" + TAG + "</tool_call>" + PAIR + WITH_JSON, [ARGS], parallel=False)

    def test_literal_parameters_keep_string_schema_and_whitespace(self):
        for value in ('007', 'true', '  quote " {\n\n  next ', 'x</tool_call>y', 'a > {"x":1}'):
            self.check("<tool_call>" + TAG.replace("東京", value) + "</tool_call>", [{"city": value, "n": 2}])

    def test_empty_pair_stays_visible_without_a_valid_call(self):
        for suffix in ("", " \t", "\n<funct", "word", "<function=undeclared></function>",
                       "<function=lookup>no</function>", "<function=lookup>{bad}</function>",
                       "  <function=lookup><parameter=city>x"):
            text = PAIR + suffix
            self.check(text, [], text, rejected=1)
        self.check(PAIR + " prose " + TAG, [ARGS], PAIR + " prose ", rejected=1)
        self.check(PAIR + PAIR + TAG, [ARGS], PAIR, rejected=1)

    def test_failures_do_not_swallow_the_next_frame(self):
        for bad in ("<function= >","<function=look up></function>",
                    "<function=lookup><parameter= n>1</parameter><parameter=n>2</parameter></function>",
                    "<function=lookup>{bad}</function>"):
            frame = "<tool_call>" + bad + "</tool_call>"
            self.check(frame + FORMS[0][0], [ARGS], frame, rejected=1)
        denied = "<tool_call><function=other></function></tool_call>"
        self.check(denied + PAIR + TAG, [ARGS], denied, filtered=1)

    def test_code_and_length_limit(self):
        for example in ("\x60" + PAIR + TAG + "\x60", "~~~xml\n" + FORMS[0][0] + "\n~~~\n"):
            self.check(example + TAG, [ARGS], example)
        partial = "<tool_call>" + TAG
        self.check(partial, [], partial, reason="length")
        self.check(partial, [ARGS])
        cut = PAIR + "\n<function=lookup>{"
        self.check(cut, [], cut, reason="length", rejected=1)

    def test_bounded_gap(self):
        gap = " " * 4097
        parser = server.ToolCallParser("chatml_qwen", tools=TOOLS)
        events = parser.feed(PAIR + gap)
        self.assertEqual("".join(e["content"] for e in events), PAIR + gap)
        self.assertEqual(parser.rejected, 1)
        self.assertEqual(len(parser.feed(TAG)[0]["tool_calls"]), 1)
        self.assertEqual(parser.finish(), [])


class Handler278(unittest.TestCase):
    """Exercise actual request translators with synthetic one-byte token callbacks."""
    def setUp(self):
        from test_wave15n_tool_calls import Tokenizer
        from test_worker_capabilities import worker_with_handshake

        worker = worker_with_handshake(b"@@CAP sampling=0 vision=0\n")
        worker.arch, worker.eos_id, worker.native_text_chat = "qwen3", -1, ""

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            for token in self.output:
                on_token(token)
                if on_flush:
                    on_flush()
            return len(self.output), "stop"

        worker.generate_with_reason = generate
        pool = server.ReplicaPool([server.ReplicaWorker(0, "mock", worker, None)])
        self.handler = server.make_http_handler(pool, Tokenizer(), "mock", "qwen", ["mock"], 0,
                                                tool_dialect="auto", chat_template=TEMPLATE)

    def post(self, path, stream, text):
        from test_wave15l_serving import make_request, run
        self.output = text.encode()
        payload = {"messages": [{"role": "user", "content": "go"}], "stream": stream,
                   "tools": TOOLS, "max_tokens": 512}
        if path == "/v1/messages":
            payload["tools"] = [{"name": "lookup", "input_schema": SCHEMA}]
        status, headers, raw = run(make_request(self.handler, path, payload))
        self.assertEqual(status, 200, raw)
        self.assertNotIn("X-Arcane-Warning", headers)
        if stream and path != "/api/chat":
            lines = [s[6:] for s in raw.splitlines() if s.startswith(b"data: ")]
            if path == "/v1/chat/completions":
                self.assertEqual(lines.pop(), b"[DONE]")
        else:
            lines = raw.splitlines() if stream else [raw]
        rows = [json.loads(line) for line in lines]
        self.assertTrue(rows)
        for row in rows:
            self.assertNotIn("x_arcane_warning", row)
        return rows

    def test_openai(self):
        for text, args in FORMS:
            for stream in (False, True):
                with self.subTest(stream=stream, text=text):
                    rows = self.post("/v1/chat/completions", stream, text)
                    choices = [row["choices"][0] for row in rows]
                    self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
                    parts = [c["delta" if stream else "message"] for c in choices]
                    self.assertFalse(any(p.get("content") for p in parts))
                    call, = [c for p in parts for c in p.get("tool_calls", [])]
                    self.assertEqual(call.get("index"), 0 if stream else None)
                    fn = call["function"]
                    self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("lookup", args))

    def test_ollama(self):
        for text, args in FORMS:
            for stream in (False, True):
                with self.subTest(stream=stream, text=text):
                    rows = self.post("/api/chat", stream, text)
                    self.assertTrue(rows[-1]["done"])
                    self.assertEqual(rows[-1]["done_reason"], "stop")
                    self.assertFalse(any(row["message"]["content"] for row in rows))
                    call, = [c for row in rows for c in row["message"].get("tool_calls", [])]
                    self.assertEqual(call["function"], {"name": "lookup", "arguments": args})

    def test_anthropic(self):
        for text, args in FORMS:
            for stream in (False, True):
                with self.subTest(stream=stream, text=text):
                    rows = self.post("/v1/messages", stream, text)
                    if stream:
                        self.assertEqual(rows[-1]["type"], "message_stop")
                        self.assertEqual(rows[-2]["delta"]["stop_reason"], "tool_use")
                        block, = [r["content_block"] for r in rows if r["type"] == "content_block_start"]
                        parts = [r["delta"] for r in rows if r["type"] == "content_block_delta"]
                        actual = json.loads("".join(p["partial_json"] for p in parts))
                    else:
                        self.assertEqual(rows[0]["stop_reason"], "tool_use")
                        block, = rows[0]["content"]
                        actual = block["input"]
                    self.assertEqual((block["type"], block["name"], actual), ("tool_use", "lookup", args))


if __name__ == "__main__":
    unittest.main()
