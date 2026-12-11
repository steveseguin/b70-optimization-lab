"""Wave-15N: chatml_qwen name-tag tool calls (issue #278).

Covers the <function=name><parameter=key>value</parameter></function> form
inside, around and without <tool_call> markers, mixed with Hermes JSON calls,
for the incremental parser (every split) and both HTTP response modes.
"""
import json
import random
import tracemalloc
import unittest

import universal_server as server
from universal_server import ToolCallParser
from test_wave15l_serving import make_request, run
from test_worker_capabilities import worker_with_handshake


def tool(name, **props):
    return {"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": props}}}


TOOLS = [
    tool("read_file", path={"type": "string"}),
    tool("write_file", path={"type": "string"}, content={"type": "string"}),
    tool("search", query={"type": "string"}, limit={"type": "integer"}),
    tool("run", cmd={}, flags={}),
    tool("noop"),
]
MARKUP = ("<tool_call", "</tool_call", "<function=", "</function", "<parameter=", "</parameter")


def chunks(text, widths):
    out, pos, i = [], 0, 0
    while pos < len(text):
        out.append(text[pos:pos + widths[i % len(widths)]])
        pos += widths[i % len(widths)]
        i += 1
    return out


def run_parser(pieces, tools=None, finish_reason="stop"):
    parser = ToolCallParser("chatml_qwen", "", tools)
    events = [event for piece in pieces for event in parser.feed(piece)]
    events.extend(parser.finish(finish_reason))
    content = [event["content"] for event in events if "content" in event]
    calls = [call for event in events for call in event.get("tool_calls", [])]
    return content, calls, parser


def summary(calls):
    return [(c["index"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


class NameTagDecodingTest(unittest.TestCase):
    """Whole-string decoding: what each emission variant turns into."""

    def parse(self, text, tools=None, finish_reason="stop"):
        content, calls, parser = run_parser([text], tools, finish_reason)
        for call in calls:
            self.assertEqual(call["type"], "function")
            self.assertRegex(call["id"], r"^call_[0-9a-f]{32}$")
            self.assertIsInstance(call["function"]["arguments"], str)
        return "".join(content), [(name, args) for _, name, args in summary(calls)], parser

    def assert_calls(self, text, expected, prose="", tools=None):
        content, calls, parser = self.parse(text, tools)
        self.assertEqual(calls, expected)
        self.assertEqual(content, prose)
        self.assertEqual(parser.rejected, 0)

    def test_hermes_json_regression(self):
        self.assert_calls('<tool_call>\n{"name": "search", "arguments": {"query": "b70", "limit": 3}}\n</tool_call>',
                          [("search", {"query": "b70", "limit": 3})])
        self.assert_calls('<tool_call>{"name":"search","arguments":"{\\"query\\":\\"x\\"}"}</tool_call>',
                          [("search", {"query": "x"})])
        self.assert_calls('<tool_call>{"name":"noop"}</tool_call>', [("noop", {})])

    def test_hermes_parameters_key_is_not_dropped(self):
        self.assert_calls('<tool_call>{"name": "search", "parameters": {"query": "q"}}</tool_call>',
                          [("search", {"query": "q"})])

    def test_marker_open_close_function_eq(self):
        self.assert_calls("<tool_call><function=search><parameter=query>b70</parameter></function></tool_call>",
                          [("search", {"query": "b70"})])
        self.assert_calls("<tool_call><function=run><parameter=cmd>1</parameter></function></tool_call>",
                          [("run", {"cmd": 1})])

    def test_newlines_and_whitespace_around_tags(self):
        text = ("<tool_call>\n  <function=search>\n\n<parameter=query>\nb70 kernels\n</parameter>\n"
                "\t<parameter=limit>\n5\n</parameter>\n</function>\n\n</tool_call>")
        self.assert_calls(text, [("search", {"query": "b70 kernels", "limit": 5})])

    def test_multiline_code_keeps_indentation(self):
        code = "def f(x):\n    if x:\n\n        return {'a': [1, 2]}\n    return None\n"
        text = ("<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a.py\n</parameter>\n"
                "<parameter=content>\n" + code + "\n</parameter>\n</function>\n</tool_call>")
        self.assert_calls(text, [("write_file", {"path": "/tmp/a.py", "content": code})])
        # Only one framing newline is markup; the rest is the value.
        self.assert_calls("<tool_call><function=run><parameter=cmd>\n\n  ls\n\n</parameter></function></tool_call>",
                          [("run", {"cmd": "\n  ls\n"})])
        self.assert_calls("<tool_call><function=run><parameter=cmd>\r\nls -l\r\n</parameter></function></tool_call>",
                          [("run", {"cmd": "ls -l"})])

    def test_parameter_value_coercion_without_schema(self):
        values = {
            "42": 42, "-1.5": -1.5, "true": True, "false": False, "null": None,
            "[1, \"two\", {\"x\": 3}]": [1, "two", {"x": 3}], "{\"k\": [true]}": {"k": [True]},
            "\"quoted string\"": "quoted string", "plain text": "plain text", "": "",
            "NaN": "NaN", "Infinity": "Infinity", "-Infinity": "-Infinity", "1e999": "1e999",
            "{not json": "{not json", "01": "01", "  spaced  ": "  spaced  ", "[1, 2": "[1, 2",
        }
        for raw, expected in values.items():
            with self.subTest(raw=raw):
                self.assert_calls(f"<tool_call>\n<function=run>\n<parameter=cmd>\n{raw}\n</parameter>\n"
                                  "</function>\n</tool_call>", [("run", {"cmd": expected})])

    def test_string_typed_schema_keeps_literal_text(self):
        text = ("<tool_call><function=write_file><parameter=path>123</parameter>"
                "<parameter=content>{\"a\": 1}</parameter></function></tool_call>")
        self.assert_calls(text, [("write_file", {"path": "123", "content": '{"a": 1}'})], tools=TOOLS)
        self.assert_calls(text, [("write_file", {"path": 123, "content": {"a": 1}})])  # no schema known
        typed = ("<tool_call><function=search><parameter=query>true</parameter>"
                 "<parameter=limit>7</parameter></function></tool_call>")
        self.assert_calls(typed, [("search", {"query": "true", "limit": 7})], tools=TOOLS)
        union = [tool("run", cmd={"type": ["string", "null"]})]
        self.assert_calls("<tool_call><function=run><parameter=cmd>[1]</parameter></function></tool_call>",
                          [("run", {"cmd": "[1]"})], tools=union)

    def test_empty_and_json_argument_functions(self):
        self.assert_calls("<tool_call><function=noop></function></tool_call>", [("noop", {})])
        self.assert_calls("<tool_call>\n<function=noop>\n</function>\n</tool_call>", [("noop", {})])
        self.assert_calls('<tool_call><function=search>{"query": "b70", "limit": 2}</function></tool_call>',
                          [("search", {"query": "b70", "limit": 2})])
        content, calls, _ = run_parser(["<tool_call><function=noop></function></tool_call>"])
        self.assertEqual(calls[0]["function"]["arguments"], "{}")

    def test_multiple_functions_in_one_marker(self):
        text = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n"
                "<function=read_file>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>")
        self.assert_calls(text, [("read_file", {"path": "a.py"}), ("read_file", {"path": "b.py"})])

    def test_multiple_markers_with_prose(self):
        text = ("Let me check.\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
                "</function>\n</tool_call>\nAnd then:\n<tool_call>\n<function=search>\n<parameter=query>\nx\n"
                "</parameter>\n</function>\n</tool_call>\nDone.")
        self.assert_calls(text, [("read_file", {"path": "a.py"}), ("search", {"query": "x"})],
                          prose="Let me check.\n\nAnd then:\n\nDone.")

    def test_mixed_hermes_and_name_tag_calls(self):
        text = ('<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n</tool_call>\n'
                "<tool_call>\n<function=search>\n<parameter=query>\nb\n</parameter>\n</function>\n</tool_call>")
        self.assert_calls(text, [("read_file", {"path": "a"}), ("search", {"query": "b"})], prose="\n")
        inside = ('<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n'
                  "<function=noop></function>\n</tool_call>")
        self.assert_calls(inside, [("read_file", {"path": "a"}), ("noop", {})])

    def test_lenient_closures_inside_a_closed_marker(self):
        self.assert_calls("<tool_call><function=search><parameter=query>x</parameter></tool_call>",
                          [("search", {"query": "x"})])
        self.assert_calls("<tool_call><function=search><parameter=query>x\n<parameter=limit>2\n</function>"
                          "</tool_call>", [("search", {"query": "x", "limit": 2})])
        self.assert_calls("<tool_call><function=search><parameter=query>x</tool_call>",
                          [("search", {"query": "x"})])
        # A repeated opener before the previous one closed is markup, not a value.
        self.assert_calls("<tool_call><function=noop></function>\n<tool_call><function=noop></function></tool_call>",
                          [("noop", {}), ("noop", {})])

    def test_unclosed_marker_at_end_of_turn(self):
        text = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n"
        self.assert_calls(text, [("search", {"query": "x"})])
        self.assert_calls('<tool_call>{"name": "noop", "arguments": {}}', [("noop", {})])
        # The length limit cut the turn: never promote it to a call.
        content, calls, _ = self.parse(text, finish_reason="length")
        self.assertEqual((content, calls), (text, []))
        # At EOF every block must be closed; a dangling parameter stays text.
        for partial in ("<tool_call><function=search><parameter=query>x",
                        "<tool_call><function=search><parameter=query>x</parameter>",
                        "<tool_call>\n<function=sea"):
            with self.subTest(partial=partial):
                content, calls, parser = self.parse(partial)
                self.assertEqual((content, calls, parser.rejected), (partial, [], 1))

    def test_malformed_frames_are_returned_verbatim(self):
        for text in (
            "<tool_call><function=search><parameter=query>x</parameter><parameter=query>y</parameter>"
            "</function></tool_call>",                                           # duplicate key
            "<tool_call><function=search>junk<parameter=q>x</parameter></function></tool_call>",
            "<tool_call><function=search>{\"query\": 1} extra</function></tool_call>",
            "<tool_call><function=search>[1, 2]</function></tool_call>",
            "<tool_call><function=search></function> trailing prose</tool_call>",
            "<tool_call><function search><parameter=q>x</parameter></function></tool_call>",
            "<tool_call><function=><parameter=q>x</parameter></function></tool_call>",
            "<tool_call></tool_call>",
            "<tool_call>just words</tool_call>",
        ):
            with self.subTest(text=text):
                content, calls, parser = self.parse("A " + text + " B")
                self.assertEqual((content, calls, parser.rejected), ("A " + text + " B", [], 1))

    def test_bare_function_block(self):
        self.assert_calls("<function=search>\n<parameter=query>\nx\n</parameter>\n</function>",
                          [("search", {"query": "x"})], tools=TOOLS)
        self.assert_calls("Checking.\n<function=noop></function>\nOk.", [("noop", {})],
                          prose="Checking.\n\nOk.", tools=TOOLS)
        # A stray closer straight after a decoded call is markup residue.
        self.assert_calls("<function=noop></function>\n</tool_call>", [("noop", {})], prose="\n", tools=TOOLS)
        self.assert_calls("<tool_call><function=noop></function></tool_call></tool_call>", [("noop", {})])

    def test_bare_function_false_positive_guards(self):
        for text in (
            "In HTML, <function>foo</function> is not a tag.",
            "The syntax is `<function=search></function>` inline.",
            "Example:\n```xml\n<function=search><parameter=query>x</parameter></function>\n```\nThat is all.",
            "~~~\n```\n```\n<function=undeclared><parameter=a>1</parameter></function>",
            "<function=search><parameter=query>never closed",
            "<function=>x</function>",
            "<function=sea rch></function>",
            "Text then </tool_call> with no call before it.",
        ):
            with self.subTest(text=text):
                content, calls, parser = self.parse(text, tools=TOOLS)
                self.assertEqual((content, calls, parser.rejected), (text, [], 0))
        # After a closed fence, a real call is recognized again.
        self.assert_calls("```\ncode\n```\n<function=noop></function>", [("noop", {})],
                          prose="```\ncode\n```\n", tools=TOOLS)

    def test_bare_calls_without_known_tools_need_a_plain_name(self):
        self.assert_calls("<function=anything.v2></function>", [("anything.v2", {})])
        content, calls, _ = self.parse("<function=a/b></function>")
        self.assertEqual((content, calls), ("<function=a/b></function>", []))


CORPUS = [
    "Plain answer with no calls at all. a < b and c > d.",
    '<tool_call>\n{"name": "search", "arguments": {"query": "</tool_call>", "limit": 1}}\n</tool_call>',
    "<tool_call><function=search><parameter=query>b70</parameter></function></tool_call>",
    ("Before.\n<tool_call>\n<function=write_file>\n<parameter=path>\nx.py\n</parameter>\n<parameter=content>\n"
     "def f():\n    return '<b>'\n\n\n</parameter>\n</function>\n<function=noop>\n</function>\n</tool_call>\n"
     "Between <tool_call>{\"name\":\"run\",\"arguments\":{\"cmd\":[1,true,null]}}</tool_call> after."),
    "<tool_call>\n<function=search>\n<parameter=query>\nunclosed at stop\n</parameter>\n</function>\n",
    "<function=search><parameter=limit>3</parameter></function>\n</tool_call>\nDone.",
    "```\n<function=search><parameter=query>fenced</parameter></function>\n```\n<function=noop></function>",
    "Broken <tool_call><function=search><parameter=query>x</parameter>oops</function></tool_call> tail",
    "ends mid-marker <tool_ca",
    "ends with <function=searc",
    "Zürich → 東京 <tool_call><function=search><parameter=query>\nÜnïcödé ✓\n</parameter></function></tool_call>",
]


class StreamingParityTest(unittest.TestCase):
    """Every split of a reply must give the same calls and prose as the whole reply."""

    def check(self, text, pieces):
        whole_content, whole_calls, _ = run_parser([text], TOOLS)
        content, calls, _ = run_parser(pieces, TOOLS)
        self.assertEqual("".join(content), "".join(whole_content))
        self.assertEqual(summary(calls), summary(whole_calls))
        self.assertEqual([c["index"] for c in calls], list(range(len(calls))))
        if calls:
            # Whatever was decoded left no markup fragment in any content delta.
            for delta in content:
                for marker in MARKUP:
                    if marker not in "".join(whole_content):
                        self.assertNotIn(marker, delta)
                for n in range(1, max(map(len, MARKUP))):
                    tail = delta[-n:]
                    if tail.startswith("<") and any(m.startswith(tail) for m in MARKUP):
                        self.assertIn(tail, "".join(whole_content))

    def test_every_fixed_width_split(self):
        for text in CORPUS:
            for width in range(1, 12):
                with self.subTest(text=text[:30], width=width):
                    self.check(text, chunks(text, [width]))

    def test_random_splits(self):
        rng = random.Random(278)
        for text in CORPUS:
            for trial in range(40):
                widths = [rng.randint(1, 9) for _ in range(len(text))]
                with self.subTest(text=text[:30], trial=trial):
                    self.check(text, chunks(text, widths))

    def test_every_single_cut_point(self):
        for text in CORPUS:
            for cut in range(1, len(text)):
                with self.subTest(text=text[:30], cut=cut):
                    self.check(text, [text[:cut], text[cut:]])

    def test_expected_corpus_outcomes(self):
        outcomes = []
        for text in CORPUS:
            content, calls, parser = run_parser(chunks(text, [1]), TOOLS)
            outcomes.append(([name for _, name, _ in summary(calls)], parser.rejected))
        self.assertEqual(outcomes, [
            ([], 0), (["search"], 0), (["search"], 0), (["write_file", "noop", "run"], 0), (["search"], 0),
            (["search"], 0), (["noop"], 0), ([], 1), ([], 0), ([], 0), (["search"], 0),
        ])
        content, calls, _ = run_parser(chunks(CORPUS[3], [1]), TOOLS)
        self.assertEqual("".join(content), "Before.\n\nBetween  after.")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["content"], "def f():\n    return '<b>'\n\n")

    def test_emitted_prose_is_released(self):
        # Later bare candidates and stray closers only need bounded state about earlier prose.
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self.addCleanup(tracemalloc.stop)
        for dialect, call in (("chatml_qwen", "<function=noop></function>"),
                              ("generic_json", '{"name":"noop","arguments":{}}')):
            with self.subTest(dialect=dialect):
                parser = ToolCallParser(dialect, "", TOOLS)
                self.assertIn("tool_calls", parser.feed(call)[0])
                start_bytes = tracemalloc.get_traced_memory()[0]
                for i in range(256):
                    prose = f"{i} {'x' * 1024} <function=undeclared>\n"
                    self.assertEqual("".join(d["content"] for d in parser.feed(prose)), prose)
                retained = tracemalloc.get_traced_memory()[0] - start_bytes
                self.assertLess(retained, 64 * 1024, "parser retained previously emitted prose")


class Tokenizer:
    """One byte per token, so the server streams the reply one character at a time."""

    def __init__(self):
        self.special = {}
        self.piece_json_bytes = [json.dumps(chr(i)).encode() if i < 128 else None for i in range(256)]

    def encode(self, text, parse_special=True):
        if parse_special and text.startswith(("<", "[")) and text.endswith((">", "]")):
            return [self.special.setdefault(text, 256 + len(self.special))]
        return list(text.encode())

    def piece_bytes(self, tid):
        return bytes([tid]) if tid < 256 else b""


class HttpParityTest(unittest.TestCase):
    TEMPLATE = "{% if tools %}<tool_call>{% endif %}<|im_start|>"

    def setUp(self):
        engine = worker_with_handshake(b"@@CAP sampling=0 vision=0\n")
        engine.arch, engine.eos_id, engine.native_text_chat = "qwen3", -1, ""
        self.output, self.reason = b"", "stop"

        def generate(ids, limit, stops, on_token, on_flush=None, on_prefill=None, **kw):
            for tid in self.output:
                on_token(tid)
                if on_flush:
                    on_flush()
            return len(self.output), self.reason

        engine.generate_with_reason = generate
        pool = server.ReplicaPool([server.ReplicaWorker(0, "mock", engine, None)])
        self.handler = server.make_http_handler(pool, Tokenizer(), "mock", "qwen", ["mock"], 0,
                                                tool_dialect="auto", chat_template=self.TEMPLATE)

    def post(self, stream, tools):
        request = make_request(self.handler, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "go"}], "tools": tools, "stream": stream})
        status, headers, raw = run(request)
        body = raw.decode()
        self.assertEqual(status, 200, body)
        if not stream:
            choice = json.loads(body)["choices"][0]
            msg = choice["message"]
            return msg.get("content"), msg.get("tool_calls", []), choice["finish_reason"], headers.get("X-Arcane-Warning")
        lines = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines.pop(), "[DONE]")
        events = [json.loads(line) for line in lines]
        choices = [ev["choices"][0] for ev in events]
        deltas = [c["delta"] for c in choices]
        if self.clean:
            for delta in deltas:
                for marker in MARKUP:
                    self.assertNotIn(marker, delta.get("content") or "")
        content = "".join(d.get("content") or "" for d in deltas)
        calls = [call for d in deltas for call in d.get("tool_calls", [])]
        return content, calls, choices[-1]["finish_reason"], events[-1].get("x_arcane_warning")

    def both(self, reply, reason="stop", clean=True, tools=TOOLS):
        self.output, self.reason, self.clean = reply.encode(), reason, clean
        return self.post(False, tools), self.post(True, tools)

    def assert_reply(self, reply, prose, functions, finish, **kwargs):
        for mode, result in zip(("json", "sse"), self.both(reply, **kwargs)):
            with self.subTest(mode=mode):
                content, calls, reason, warning = result
                expected_content = None if mode == "json" and functions and prose == "" else prose
                self.assertEqual((content, reason, warning), (expected_content, finish, None))
                self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls],
                                 functions)

    def test_markdown_examples_before_a_real_call(self):
        bare = "<function=noop></function>"
        for example in (bare, "<tool_call>" + bare + "</tool_call>"):
            for prose in (f"Use `example: {example}` here.\n", f"~~~xml\n{example}\n~~~\n"):
                with self.subTest(prose=prose):
                    self.assert_reply(prose + bare, prose, [("noop", {})], "tool_calls", clean=False)

    def test_literal_outer_close_in_parameter(self):
        reply = "<tool_call><function=write_file><parameter=content>A</tool_call>B</parameter></function>"
        for ending in ("</tool_call>", ""):
            with self.subTest(ending=ending):
                self.assert_reply(reply + ending, "", [("write_file", {"content": "A</tool_call>B"})], "tool_calls")

    def test_natural_stop_with_missing_parameter_close(self):
        reply = "<tool_call><function=search><parameter=query>x</function>"
        plain, streamed = self.both(reply, clean=False)
        self.assertEqual(plain, streamed)
        self.assertEqual(plain[:3], (reply, [], "stop"))
        self.assertIn("1 tool-call frame(s) could not be decoded", plain[3])

    def test_undeclared_bare_name_before_valid_call(self):
        prose = "See <function=name>. Then "
        reply = prose + "<tool_call><function=noop></function></tool_call>"
        self.assert_reply(reply, prose, [("noop", {})], "tool_calls", clean=False)

    def test_nullable_anyof_string_stays_literal(self):
        tools = [tool("search", query={"anyOf": [{"type": "null"}, {"type": "string"}]})]
        reply = "<tool_call><function=search><parameter=query>123</parameter></function></tool_call>"
        self.assert_reply(reply, "", [("search", {"query": "123"})], "tool_calls", tools=tools)

    def test_implicit_parameter_close_preserves_trailing_whitespace(self):
        reply = "<tool_call><function=write_file><parameter=content>tail   \n\n</tool_call>"
        self.assert_reply(reply, "", [("write_file", {"content": "tail   \n"})], "tool_calls")

    def test_completed_bare_call_before_length_cut(self):
        cut = "<tool_call><function=search><parameter=query>x"
        reply = "<function=noop></function>" + cut
        self.assert_reply(reply, cut, [("noop", {})], "length", reason="length", clean=False)

    def test_name_tag_calls_stream_and_non_stream_agree(self):
        reply = ("I'll look.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n"
                 "</function>\n<function=search>\n<parameter=query>\nTODO\n</parameter>\n<parameter=limit>\n4\n"
                 "</parameter>\n</function>\n</tool_call>")
        (content, calls, finish, warning), (s_content, s_calls, s_finish, s_warning) = self.both(reply)
        expected = [("read_file", {"path": "src/main.py"}), ("search", {"query": "TODO", "limit": 4})]
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls], expected)
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in s_calls], expected)
        self.assertEqual([c["index"] for c in s_calls], [0, 1])
        self.assertNotIn("index", calls[0])
        self.assertEqual((content, s_content), ("I'll look.\n", "I'll look.\n"))
        self.assertEqual((finish, s_finish), ("tool_calls", "tool_calls"))
        self.assertEqual((warning, s_warning), (None, None))

    def test_unclosed_marker_and_bare_call(self):
        for reply in ("<tool_call>\n<function=noop>\n</function>\n",
                      "<function=noop></function>\n</tool_call>"):
            with self.subTest(reply=reply):
                (content, calls, finish, _), (s_content, s_calls, s_finish, _) = self.both(reply)
                self.assertIsNone(content)
                self.assertEqual(s_content.strip(), "")
                self.assertEqual([c["function"] for c in calls], [{"name": "noop", "arguments": "{}"}])
                self.assertEqual([c["function"] for c in s_calls], [{"name": "noop", "arguments": "{}"}])
                self.assertEqual((finish, s_finish), ("tool_calls", "tool_calls"))

    def test_length_cut_and_malformed_stay_visible(self):
        cut = "<tool_call>\n<function=noop>\n</function>\n"
        (content, calls, finish, _), (s_content, s_calls, s_finish, _) = self.both(cut, "length", clean=False)
        self.assertEqual((content, calls, finish), (cut, [], "length"))
        self.assertEqual((s_content, s_calls, s_finish), (cut, [], "length"))
        bad = "<tool_call>oops</tool_call>"
        (content, calls, finish, warning), (s_content, s_calls, s_finish, s_warning) = self.both(bad, clean=False)
        self.assertEqual((content, calls, finish), (bad, [], "stop"))
        self.assertEqual((s_content, s_calls, s_finish), (bad, [], "stop"))
        self.assertIn("1 tool-call frame(s) could not be decoded", warning)
        self.assertEqual(s_warning, warning)


if __name__ == "__main__":
    unittest.main()
