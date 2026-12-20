"""CPU-only Muse Glimmer 1.5 prompt and OpenAI wire tests with one token per UTF-8 byte."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import universal_server as server
else:
    import universal_server as server


F1 = {"type": "function", "function": {"name": "f1", "description": "Look up café", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}}}}}
F2 = {"type": "function", "function": {"name": "f2"}}
TOOLS = [F1, F2]
NAMESPACE = {"type": "namespace", "name": "z", "description": "Tools", "defer_loading": True,
             "tools": [{"name": "hidden"}, {"type": "function", "function": {"name": "ready", "defer_loading": False}}]}
USER = {"role": "user", "content": "Check"}
IMAGE = {"type": "image_url", "image_url": {"url": "picture"}}
CALL = ('<atem:function_calls>\n<atem:invoke name="f1">\n'
        '<atem:parameter name="city"> Zürich </atem:parameter>\n'
        '<atem:parameter name="n">2</atem:parameter>\n'
        '</atem:invoke>\n</atem:function_calls>')
BARE = '<atem:invoke name="f2">\n</atem:invoke>'
F1_RESULT = ("f1", {"city": " Zürich ", "n": 2})


def render(messages, **kwargs):
    return "".join(t for t, _ in server._format_muse_segments(messages, **kwargs))


class MusePromptTests(unittest.TestCase):
    def test_detection(self):
        self.assertIn("muse_atem", server.TOOL_DIALECT_CHOICES)
        self.assertEqual(server.detect_tool_dialect("", arch="muse-glimmer"), "muse_atem")
        for marker in ('<atem:invoke name="', "<atem:function_calls>"):
            self.assertEqual(server.detect_tool_dialect(marker), "muse_atem")

    def test_system_and_generation_segments(self):
        segs = server._format_muse_segments([USER], effort="medium")
        self.assertEqual(segs[:4], [("<|begin_of_text|>", True), ("<|start|>", True),
                                    ("system", False), ("<|message|>", True)])
        self.assertEqual(segs[-2:], [("<|start|>", True), ("assistant", False)])
        self.assertEqual([t for t, special in segs if special], [
            "<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>",
            "<|start|>", "<|message|>", "<|eot|>", "<|start|>"])
        self.assertEqual("".join(t for t, _ in segs),
                         "<|begin_of_text|><|start|>system<|message|>"
                         "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                         "Knowledge cutoff: 2026-02-28.\n\nReasoning strength: 32.\n\n"
                         "Use the appropriate recipient for each message:\n\n"
                         '- "self": private reasoning and tool planning.\n'
                         '- "commentary": user-visible intermediate updates while the assistant will continue working, '
                         'including messages sent to the user before or between tool calls.\n'
                         '- "user": messages that end the assistant turn, such as a completed response or '
                         "clarification question that waits for the user's reply; do not use for pre-tool updates "
                         'or partial responses.\n\n# Valid recipients: "self", "commentary", "user".'
                         '<|eot|><|start|>user<|message|>Check<|eot|><|start|>assistant')

    def test_reasoning_and_leading_instructions(self):
        for effort, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)):
            self.assertIn(f"Reasoning strength: {strength}.", render([USER], effort=effort))
        for variant in ("Reasoning effort", "Reasoning Effort", "reasoning effort", "REASONING EFFORT"):
            text = render([{"role": "developer", "content": variant + ": 8."},
                           {"role": "system", "content": "Second <|message|>"}, USER], effort="high")
            self.assertIn(variant.replace("effort", "strength").replace("Effort", "Strength")
                          .replace("EFFORT", "STRENGTH") + ": 8.", text)
            self.assertEqual(text.lower().count("reasoning strength:"), 1)
            self.assertIn("<|start|>system<|message|>Second < |message|><|eot|>", text)

    def test_namespaces_deferral_and_schema(self):
        tools = [NAMESPACE, F1, F2, {"type": "namespace", "name": "A", "tools": [
            {"name": "later", "description": "More", "defer_loading": True},
            {"name": "now", "parameters": {"type": "object", "additionalProperties": True}}]}]
        original = json.dumps(tools)
        prompt = server.ToolPrompt("muse_atem", "")
        self.assertEqual(prompt.prepare({"tools": tools}, [USER], native=True, arch="muse-glimmer"), [USER])
        text = render([USER], tools=prompt.muse_tools)
        self.assertEqual(json.dumps(tools), original)
        self.assertIn('You can invoke a function by writing a "<atem:function_calls>" block', text)
        self.assertIn('// Tool metadata\n{"name": "z", "description": "Tools [deferred: use tool_search to '
                      'discover functions]", "has_deferred_functions": true}\n{"name": "", "description": ""}\n'
                      '{"name": "A", "description": ""}\n// Function schemas\n', text)
        self.assertEqual(text.count('{"name": "", "description": ""}'), 1)
        self.assertNotIn("z.hidden", text)
        self.assertIn('{"name": "A.later", "description": "More [deferred: use tool_search to load full schema]", '
                      '"defer_loading": true}', text)
        for name in ("z.ready", "f2"):
            self.assertIn('{"name": "' + name + '", "description": "", "parameters": {"type": "object", '
                          '"properties": {}, "additionalProperties": false}}', text)
        self.assertIn('"additionalProperties": true}', text)
        self.assertIn('"n": {"type": "integer"}}, "additionalProperties": false}', text)
        self.assertIn('to=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>', text)
        self.assertIn('Tool Use Constraints:\nYou can only invoke one tool call in a single message.', text)
        self.assertIn('# Valid recipients: "self", "commentary", "A.*", "[func_name] (e.g., f1)", "z.*", "user".', text)

    def test_structured_history_and_images(self):
        marker = "\x00ARCANEMARK0123\x00"
        history = [
            {"role": "user", "content": [{"type": "text", "text": "<image><video><|start|>" + marker}]},
            {"role": "assistant", "reasoning_content": "why<|eot|>", "content": "Checking", "tool_calls": [
                {"type": "function", "id": "one", "function": {"name": "f1",
                 "arguments": json.dumps(F1_RESULT[1])}},
                {"type": "function", "id": "two", "function": {"name": "f2", "arguments": {
                    "a&<>'\"\r\n": True, "b": None, "c": [1, 2], "d": {"é": "<image>"}}}}]},
            {"role": "tool", "tool_call_id": "one",
             "content": [{"type": "text", "text": "map "}, {"type": "text", "text": marker}]},
            {"role": "tool", "tool_call_id": "two", "name": "x&<>'\"\n", "content": "ok"},
            {"role": "tool", "tool_call_id": "fallback", "content": "ok"},
        ]
        original = json.dumps(history)
        prompt = server.ToolPrompt("muse_atem", "")
        prepared = prompt.prepare({"tools": TOOLS}, history, native=True, arch="muse-glimmer")
        self.assertEqual(json.dumps(prepared), original)
        text = render(prepared, tools=prompt.muse_tools)
        self.assertTrue(text.endswith(
            "<|start|>user<|message|>< image>< video>< |start|>" + marker + "<|eot|>"
            "<|start|>assistant to=self<|message|>why< |eot|><|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking<|eom|>"
            "<|start|>assistant to=f1<|message|>" + CALL + "<|eom|>"
            '<|start|>assistant to=f2<|message|><atem:function_calls>\n<atem:invoke name="f2">\n'
            '<atem:parameter name="a&amp;&lt;&gt;&#39;&quot;  ">true</atem:parameter>\n'
            '<atem:parameter name="b">null</atem:parameter>\n'
            '<atem:parameter name="c">[1, 2]</atem:parameter>\n'
            '<atem:parameter name="d">{"é": "< image>"}</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>'
            '<|start|>tool f1<|message|><tool_output name="f1">\nmap ' + marker + '\n</tool_output><|eot|>'
            "<|start|>tool x&<>'\" <|message|>" + '<tool_output name="x&amp;&lt;&gt;&#39;&quot; ">\nok\n'
            '</tool_output><|eot|><|start|>tool fallback<|message|><tool_output name="fallback">\nok\n'
            '</tool_output><|eot|><|start|>assistant'), text)

    def test_assistant_message_endings(self):
        call = {"type": "function", "function": {"name": "f2", "arguments": {}}}
        messages = [{"role": "assistant", "tool_calls": [call]}, {"role": "assistant", "reasoning": "think"}]
        for recipient, end_turn, expected in (("user", False, "eot"), ("commentary", True, "eom"),
                                               ("self", True, "eom"), ("other", True, "eot"), ("other", False, "eom")):
            msg = {"role": "assistant", "recipient": recipient, "content": "body", "end_turn": end_turn}
            self.assertIn('</atem:function_calls><|eom|><|start|>assistant to=self<|message|>think<|eom|>'
                          f'<|start|>assistant to={recipient}<|message|>body<|{expected}|>', render(messages + [msg]))

    def test_invalid_history(self):
        for msg in ({"role": "tool", "content": "missing name"},
                    {"role": "tool", "name": "f1", "content": None},
                    {"role": "tool", "name": "f1", "content": 123},
                    {"role": "tool", "name": 123, "content": "oops"},
                    {"role": "tool", "tool_call_id": [], "content": "oops"},
                    {"role": "assistant", "tool_calls": {}},
                    {"role": "assistant", "tool_calls": [{"type": "function",
                     "function": {"name": "f1", "arguments": "[]"}}]}):
            with self.subTest(msg=msg), self.assertRaises(server.ChatRequestError):
                prompt = server.ToolPrompt("muse_atem", "")
                render(prompt.prepare({}, [msg], native=True, arch="muse-glimmer"))

    def test_reject_bad_declarations_and_choices(self):
        for req in ({"tools": [NAMESPACE, {"type": "function", "function": {"name": "z.ready"}}]},
                    {"tools": [{"type": "namespace", "name": "z", "tools": "bad"}]},
                    {"tools": [{"type": "namespace", "name": "z", "tools": [None]}]},
                    {"tools": [{"name": "bad", "description": {}, "defer_loading": True}]},
                    {"tools": [F1], "tool_choice": F2}, {"tool_choice": "required"}):
            with self.subTest(req=req), self.assertRaises(server.ChatRequestError):
                server.ToolPrompt("muse_atem", "").prepare(req, [USER], native=True, arch="muse-glimmer")


class MuseParserTests(unittest.TestCase):
    def test_every_split_preserves_message_order_and_partial_markup(self):
        broken = '<atem:invoke name="f1">'
        raw = (" to=commentary<|message|>Looking<|eom|><|start|>assistant to=f1<|message|>" + CALL +
               "<|eom|><|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=f1<|message|>" +
               broken + "<|eom|><|start|>assistant to=f2<|message|>" + BARE + "<|eot|>")
        for cut in range(len(raw) + 1):
            splitter = server.MuseStreamSplitter()
            parser = server.ToolCallParser("muse_atem", tools=TOOLS)
            events = splitter.tool_deltas(raw[:cut], parser) + splitter.tool_deltas(raw[cut:], parser)
            self.assertEqual(splitter.flush(), ("", ""))
            self.assertEqual(parser.finish("stop"), [])
            fields = []
            for event in events:
                if "tool_calls" in event:
                    fields.append(("call", event["tool_calls"][0]["function"]["name"]))
                else:
                    key, value = next(iter(event.items()))
                    if fields and fields[-1][0] == key:
                        value = fields.pop()[1] + value
                    fields.append((key, value))
            self.assertEqual(fields, [("content", "Looking"), ("call", "f1"), ("reasoning_content", "plan"),
                                      ("content", broken), ("call", "f2")], cut)

    def test_call_holdback_until_closing_tag(self):
        for frame in (CALL, BARE):
            parser = server.ToolCallParser("muse_atem", tools=TOOLS)
            for char in frame[:-1]:
                self.assertEqual(parser.feed(char), [])
            self.assertIn("tool_calls", parser.feed(frame[-1])[0])
            self.assertEqual(parser.finish("stop"), [])

    def test_escaped_names_and_literal_values(self):
        tool = {"type": "function", "function": {"name": 'a&"b'}}
        raw = ('<atem:invoke name="a&amp;&quot;b">\n'
               '<atem:parameter name="&lt;x&gt;&#39;">  &amp;  </atem:parameter>\n</atem:invoke>')
        for chunks in ([raw], list(raw)):
            parser = server.ToolCallParser("muse_atem", tools=[tool])
            events = [event for chunk in chunks for event in parser.feed(chunk)] + parser.finish("stop")
            self.assertEqual(len(events), 1)
            fn = events[0]["tool_calls"][0]["function"]
            self.assertEqual(fn["name"], 'a&"b')
            self.assertEqual(json.loads(fn["arguments"]), {"<x>'": "  &amp;  "})


class ByteTokenizer:
    special_ids = {"<|image_start|>": 256, "<|image_end|>": 257, "<|eot|>": 258, "<|end_of_text|>": 259}

    def encode(self, text, parse_special=True):
        if parse_special and text in self.special_ids:
            return [self.special_ids[text]]
        return list(text.encode())

    def piece_bytes(self, tid):
        return bytes([tid]) if tid < 256 else b""


class MuseChatTests(unittest.TestCase):
    """Run the real chat handler in memory, including the SSE emitter and image marker splicing."""

    def setUp(self):
        self.native = Mock(return_value=([42], [258, 259]))
        eng = SimpleNamespace(arch="muse-glimmer", native_text_chat="muse-glimmer", slots=1, eos_id=-1, ctx=16384,
                              capabilities={"vision": "1"}, generate_with_reason=self.generate,
                              encode_native_text_chat=self.native)
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", eng, None)])
        self.handler = server.make_http_handler(pool, ByteTokenizer(), "mock", "muse", ["0"], 0)

    def generate(self, ids, max_tokens, stops, emit, *, on_flush, on_prefill):
        self.ids = ids
        self.assertIn(258, stops)
        self.assertIn(259, stops)
        self.assertNotIn(256, stops)
        on_prefill(0)
        for token in self.output:
            emit(token)
            if on_flush:
                on_flush()
        return len(self.output), "stop"

    def chat(self, output, stream=False, **params):
        self.output = output.encode() if isinstance(output, str) else output
        req = json.dumps({"messages": [USER], "max_tokens": 2048, "stream": stream, **params}).encode()
        h = self.handler.__new__(self.handler)
        h.path = "/v1/chat/completions"
        h.headers = {"Content-Length": str(len(req))}
        h.rfile, h.wfile = io.BytesIO(req), io.BytesIO()
        h.send_response, h.send_header, h.end_headers = Mock(), Mock(), Mock()
        h.do_POST()
        raw = h.wfile.getvalue()
        self.assertEqual(h.send_response.call_args.args, (200,), raw)
        if stream:
            self.assertTrue(raw.endswith(b"data: [DONE]\n\n"), raw)
            events = [json.loads(line[6:])["choices"][0] for line in raw.splitlines() if line.startswith(b"data: {")]
            parts = [event["delta"] for event in events]
            finish = events[-1]["finish_reason"]
        else:
            choice = json.loads(raw)["choices"][0]
            parts, finish = [choice["message"]], choice["finish_reason"]
        calls = [c for p in parts for c in p.get("tool_calls", [])]
        for i, call in enumerate(calls):
            self.assertEqual(call["type"], "function")
            self.assertTrue(call["id"])
            if stream:
                self.assertEqual(call["index"], i)
            else:
                self.assertNotIn("index", call)
        self.assertEqual(len({c["id"] for c in calls}), len(calls))
        return ("".join(p.get("reasoning_content") or "" for p in parts),
                "".join(p.get("content") or "" for p in parts),
                [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls], finish)

    def check_reply(self, output, calls, *, text="", reasoning="", tools=TOOLS, **params):
        for stream in (False, True):
            with self.subTest(stream=stream, output=output):
                self.assertEqual(self.chat(output, stream, tools=tools, **params),
                                 (reasoning, text, calls, "tool_calls" if calls else "stop"))

    def test_tool_choice(self):
        for choice, directive in (("required", "Call at least one of the listed functions."),
                                  ("none", "Answer directly without calling a function."),
                                  (F2, "Call the function f2.")):
            self.chat(" to=user<|message|>ok", tools=TOOLS, tool_choice=choice, reasoning_effort="medium")
            prompt = bytes(i for i in self.ids if i < 256).decode()
            self.assertIn("\n\n" + directive + "\n\nReasoning strength: 32.", prompt)
        self.native.assert_not_called()

    def test_native_only_for_plain_chat(self):
        self.chat(" to=user<|message|>ok")
        self.native.assert_called_once()
        self.native.reset_mock()
        for params in ({"tool_choice": "none"}, {"tools": TOOLS},
                       {"messages": [{"role": "tool", "name": "f1", "content": "result"}]},
                       {"messages": [{"role": "assistant", "tool_calls": [F2]}]},
                       *({"messages": [{"role": "assistant", "content": "ok", key: "self"}, USER]}
                         for key in ("recipient", "reasoning", "reasoning_content"))):
            with self.subTest(params=params):
                self.chat(" to=user<|message|>ok", **params)
                self.native.assert_not_called()
                self.assertTrue(bytes(i for i in self.ids if i < 256).startswith(b"<|begin_of_text|>"))

    def test_images_in_native_chat_and_in_user_and_tool_segments(self):
        user = {"role": "user", "content": [IMAGE]}
        tool = {"role": "tool", "name": "f1", "content": [{"type": "text", "text": "map"}, IMAGE]}

        def native_image(messages, *args, **kwargs):
            return list(messages[0]["content"][0]["text"].encode()), [258, 259]

        self.native.side_effect = native_image
        with (patch.object(server, "_read_image", return_value=(1, 1, b"rgb")),
              patch.object(server, "_register_image", side_effect=[[900], [901], [902]])):
            self.chat(" to=user<|message|>ok", messages=[user])
            self.native.assert_called_once()
            self.assertEqual(self.ids, [256, 900, 257])
            self.chat(" to=user<|message|>ok", messages=[user, tool], tools=TOOLS)
            self.native.assert_called_once()
            marked = "".join(chr(i) if i < 256 else f"[{i}]" for i in self.ids)
            self.assertIn('<|start|>user<|message|>[256][901][257][258]<|start|>tool f1<|message|>'
                          '<tool_output name="f1">\nmap[256][902][257]\n</tool_output>[258]', marked)

    def test_single_group_and_bare_call(self):
        self.check_reply(" to=f1<|message|>" + CALL + "<|eot|>", [F1_RESULT])
        self.check_reply("<|message|>" + BARE, [("f2", {})])
        self.check_reply(BARE, [("f2", {})])
        self.check_reply("\n  " + BARE, [("f2", {})])
        self.check_reply(" to=z.ready<|message|>" + BARE.replace("f2", "z.ready"),
                         [("z.ready", {})], tools=[NAMESPACE])

    def test_control_token_ids_with_empty_pieces(self):
        with patch.dict(ByteTokenizer.special_ids, {"<|start|>": 260, "<|message|>": 261, "<|eom|>": 262}):
            ids = [*b" to=self", 261, *b"plan", 262, 260, *b"assistant to=f2", 261, *BARE.encode()]
            self.check_reply(ids, [("f2", {})], reasoning="plan")
            self.check_reply(ids, [], reasoning="plan", text=BARE, tool_choice="none")

    def test_visible_text_around_calls_and_partial_marker_at_eos(self):
        self.check_reply(" to=user<|message|>Before " + CALL + " after <atem:inv", [F1_RESULT],
                         text="Before  after <atem:inv")
        self.check_reply(" to=user<|message|>x < 3 and é <|", [], text="x < 3 and é <|")
        self.check_reply(" to=self<|message|>x <|", [], reasoning="x <|")

    def test_parallel_and_serial(self):
        output = ("<|start|>assistant to=f1<|message|>" + CALL + "<|eom|>"
                  "<|start|>assistant to=f2<|message|><atem:function_calls>\n" + BARE +
                  "\n</atem:function_calls><|eot|>")
        self.check_reply(output, [F1_RESULT, ("f2", {})])
        self.check_reply(output, [F1_RESULT], parallel_tool_calls=False)

    def test_separate_reasoning_commentary_and_call(self):
        output = (" to=self<|message|>Plan " + BARE + "<|eom|>"
                  "<|start|>assistant to=commentary<|message|>Checking…<|eom|>"
                  "<|start|>assistant to=f1<|message|>" + CALL + "<|eot|>")
        self.check_reply(output, [F1_RESULT], reasoning="Plan " + BARE, text="Checking…")

    def test_types_whitespace_and_attribute_decoding(self):
        types = {"i": "integer", "x": "number", "b": "boolean", "a": "array", "o": "object", "nil": "null",
                 "s": "string", "s2": ["string", "integer"], "mismatch": "integer", "bad": "object", "x&y": "boolean"}
        props = {key: {"type": kind} for key, kind in types.items()}
        tool = {"type": "function", "function": {"name": "f1", "parameters": {"properties": props}}}
        values = [" -7 ", "2.5", "true", "[1, 2]", '{"k": "é"}', "null", "  \n Zürich  ", " 42 ",
                  "true", "bad", "false"]
        body = "".join(f'<atem:parameter name="{key.replace("&", "&amp;")}">{v}</atem:parameter>\n'
                       for key, v in zip(types, values))
        self.check_reply(' to=f1<|message|><atem:invoke name="f&#49;">\n' + body + '</atem:invoke>',
                         [("f1", {"i": -7, "x": 2.5, "b": True, "a": [1, 2], "o": {"k": "é"}, "nil": None,
                                  "s": "  \n Zürich  ", "s2": " 42 ", "mismatch": "true", "bad": "bad", "x&y": False})],
                         tools=[tool])

    def test_fallback_for_disabled_and_undeclared(self):
        output = " to=f1<|message|>" + CALL + "<|eot|>"
        self.check_reply(output, [], text=CALL, tool_choice="none")
        self.check_reply(output, [], text=CALL, tools=None)
        self.check_reply(output, [], text=CALL, tools=[F2])
        self.check_reply(output, [], text=CALL, tool_choice=F2)
        self.check_reply(" to=other<|message|>Visible", [], text="Visible", tools=None)

    def test_malformed_or_truncated(self):
        for broken in (CALL.split("</atem:invoke>")[0], BARE.split("</atem:invoke>")[0],
                       CALL.replace("</atem:parameter>", ""), CALL.replace("</atem:invoke>", ""),
                       CALL.replace('name="n"', 'name="city"'), CALL.removesuffix("</atem:function_calls>")):
            self.check_reply(" to=f1<|message|>" + broken, [], text=broken)

    def test_malformed_call_does_not_consume_next_message(self):
        broken = '<atem:invoke name="f1">'
        output = " to=f1<|message|>" + broken + "<|eom|><|start|>assistant to=f2<|message|>" + BARE
        self.check_reply(output, [("f2", {})], text=broken)

    def test_anyof_nullable_schema_coercion(self):
        props = {
            "i": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "nil": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "b": {"oneOf": [{"type": "boolean"}, {"type": "null"}]},
            "s": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        }
        tool = {"type": "function", "function": {"name": "f1", "parameters": {"properties": props}}}
        body = (
            '<atem:parameter name="i">42</atem:parameter>\n'
            '<atem:parameter name="nil">null</atem:parameter>\n'
            '<atem:parameter name="b">true</atem:parameter>\n'
            '<atem:parameter name="s">42</atem:parameter>\n'
        )
        self.check_reply(' to=f1<|message|><atem:invoke name="f1">\n' + body + '</atem:invoke>',
                         [("f1", {"i": 42, "nil": None, "b": True, "s": "42"})],
                         tools=[tool])

    def test_invoke_lookalike_releases_immediately_and_header_capped(self):
        splitter = server.MuseStreamSplitter()
        parser = server.ToolCallParser("muse_atem", "", [F1])
        events = splitter.tool_deltas(" to=user<|message|>See <atem:invoke_helper>x</atem:invoke_helper> now", parser)
        self.assertEqual("".join(e.get("content", "") for e in events),
                         "See <atem:invoke_helper>x</atem:invoke_helper> now")
        self.assertEqual(parser.finish("stop"), [])

        hsplit = server.MuseStreamSplitter()
        hsplit.push("x" * 600)
        self.assertIsNone(hsplit.kind)
        self.assertEqual(hsplit.header, [])


if __name__ == "__main__":
    unittest.main()
