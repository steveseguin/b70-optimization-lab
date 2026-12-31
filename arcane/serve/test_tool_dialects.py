"""Template metadata and native call syntax, independent of tokenizer and HTTP."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

from universal_server import ToolCallParser, detect_tool_dialect, read_model_chat_template


class ToolDialectTests(unittest.TestCase):
    def test_template_markers(self):
        for template, expected in [
            ("{% if tools %}<tool_call>", "chatml_qwen"),
            ("<|im_start|>system {% for tool in tools %}", "chatml_qwen"),
            ("<|tool_call>call:", "gemma4"), ("<|call>", "gemma4"),
            ("<|content_invoke_tool_json|>", "inkling2"),
            ("<|tool_call_start|>", "lfm3"),
            ("[TOOL_CALLS]", "mistral_deepseek"),
            ("<｜tool▁call▁begin｜>", "mistral_deepseek"),
            ("{% for message in messages %}", "none"),
            ("{% if tools %}unsupported{% endif %}", "none"),
        ]:
            with self.subTest(template=template):
                self.assertEqual(detect_tool_dialect(template), expected)

    def test_only_true_gguf_metadata_is_read(self):
        def string(data):
            return struct.pack("<Q", len(data)) + data

        def field(key, kind, data):
            return string(key) + struct.pack("<I", kind) + data

        key = b"tokenizer.chat_template"
        decoy = field(key, 8, string(b"[TOOL_CALLS]"))
        words = [decoy, b"x"] * 257 + [b"z" * 400] * 256
        vocab = field(b"tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(words)) + b"".join(map(string, words)))
        scores = field(b"tokenizer.ggml.scores", 9, struct.pack("<IQff", 6, 2, 1, 2))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "misleading-name.gguf"
            header = b"GGUF" + struct.pack("<IQQ", 3, 1, 3)
            path.write_bytes(header + vocab + scores + field(key, 8, string(b"<|tool_call_start|>")) + decoy)
            self.assertEqual(read_model_chat_template(path), "<|tool_call_start|>")
            path.write_bytes(b"GGUF" + struct.pack("<IQQ", 2, 0, 2) + vocab + scores + decoy)
            self.assertEqual(read_model_chat_template(path), "")
            path.write_bytes(header + field(key, 8, struct.pack("<Q", 32000)))
            self.assertEqual(read_model_chat_template(path), "")

    def test_safetensors_template_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            config = path / "tokenizer_config.json"
            for template in ("<tool_call>", [{"name": "default", "template": "plain"},
                                             {"name": "tool_use", "template": "<tool_call>"}],
                             {"tool_use": "<tool_call>", "default": "plain"}):
                config.write_text(json.dumps({"chat_template": template}), encoding="utf-8")
                self.assertEqual(read_model_chat_template(path / "model.safetensors"), "<tool_call>")
            config.write_text("{}", encoding="utf-8")
            (path / "chat_template.jinja").write_text("standalone", encoding="utf-8")
            self.assertEqual(read_model_chat_template(path), "standalone")

    @staticmethod
    def parse(dialect, text, width=1):
        parser = ToolCallParser(dialect)
        events = [event for i in range(0, len(text), width) for event in parser.feed(text[i:i + width])]
        events.extend(parser.finish())
        calls = [call for event in events for call in event.get("tool_calls", [])]
        return "".join(event.get("content", "") for event in events), calls

    def test_native_payloads_across_piece_boundaries(self):
        qwen = "<tool_call>\n<function=weather>\n<parameter=city>\nToronto\n</parameter>\n</function>\n</tool_call>"
        deepseek = ("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather\n"
                    "```json\n{\"city\":\"Toronto\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>")
        for dialect, native in [
            ("chatml_qwen", '<tool_call>{"name":"weather","arguments":{"city":"Toronto"}}</tool_call>'),
            ("chatml_qwen", qwen),
            ("gemma4", '<|tool_call>call:weather{city:<|"|>Toronto<|"|>}<tool_call|>'),
            ("gemma4", '<|call>call:weather{"city":"Toronto"}<call|>'),
            ("lfm3", '<|tool_call_start|>[weather(city="Toronto")]<|tool_call_end|>'),
            ("inkling2", '<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Toronto"}}<|end_message|>'),
            ("mistral_deepseek", '[TOOL_CALLS] [{"name":"weather","arguments":{"city":"Toronto"}}]'),
            ("mistral_deepseek", deepseek),
            ("generic_json", '{"name":"weather","arguments":{"city":"Toronto"}}'),
        ]:
            for width in (1, 2, 8, 999):
                with self.subTest(dialect=dialect, width=width):
                    content, calls = self.parse(dialect, "before" + native + "after", width)
                    self.assertEqual(content, "beforeafter")
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["function"]["name"], "weather")
                    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Toronto"})
                    self.assertRegex(calls[0]["id"], r"^call_[a-f0-9]+$")

    def test_multicall_indexes_and_escaped_nesting(self):
        calls = [{"name": name, "arguments": {"a": ['"}]']}} for name in ("first", "second")]
        content, parsed = self.parse("generic_json", json.dumps(calls))
        self.assertEqual(content, "")
        self.assertEqual([call["index"] for call in parsed], [0, 1])
        self.assertNotEqual(parsed[0]["id"], parsed[1]["id"])
        self.assertEqual([json.loads(call["function"]["arguments"]) for call in parsed],
                         [call["arguments"] for call in calls])

    def test_delimiters_can_be_argument_values(self):
        args = {"text": 'Escape "this" </tool_call> delimiter'}
        text = "<tool_call>" + json.dumps({"name": "print", "arguments": args}) + "</tool_call>"
        for width in (1, 4, len(text)):
            content, calls = self.parse("chatml_qwen", text, width)
            self.assertEqual(content, "")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), args)

    def test_invalid_or_truncated_frames_are_text(self):
        for dialect, reply in [
            ("chatml_qwen", "before <tool_call>{bad}</tool_call> after"),
            ("chatml_qwen", "<tool_call>{"),
            ("chatml_qwen", "partial opening <tool_"),
            ("chatml_qwen", '<tool_call>[{"name":"f"},1]</tool_call>'),
            ("lfm3", "<|tool_call_start|>[fn(a=bad())]<|tool_call_end|>"),
            ("generic_json", 'literal {"value": "x"} and [1]'),
            ("mistral_deepseek", "[TOOL_CALLS] not json"),
        ]:
            with self.subTest(dialect=dialect, reply=reply):
                self.assertEqual(self.parse(dialect, reply), (reply, []))

    def test_prose_flows_through_while_frame_is_pending(self):
        parser = ToolCallParser("chatml_qwen")
        self.assertEqual(parser.feed("working <tool_c"), [{"content": "working "}])
        self.assertEqual(parser.feed('all>{"name":"f"}'), [])
        event, = parser.feed("</tool_call>")
        self.assertEqual(event["tool_calls"][0]["function"], {"name": "f", "arguments": "{}"})
        self.assertEqual(parser.finish(), [])

    def test_inkling2_tool_args_aliases_flat_schema_and_empty_preservation(self):
        """Wave GD: avoid silently dropping Inkling tool args under alias wrappers or flat schema keys."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "report_defect",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "symbol": {"type": "string"},
                            "error_code": {"type": "string"},
                            "severity": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "summarize",
                    "parameters": {
                        "type": "object",
                        "properties": {"input": {"type": "string"}},
                    },
                },
            },
        ]
        expected = {
            "file_path": "arcane/src/runtime/kv_ring_03.cpp",
            "symbol": "evict_oldest_slot_32k",
            "error_code": "ERR-32K-7419-ORBIT",
            "severity": "P1",
            "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp",
        }

        def parse_with_tools(text, width=7):
            parser = ToolCallParser("inkling2", tools=tools)
            events = [ev for i in range(0, len(text), width) for ev in parser.feed(text[i:i + width])]
            events.extend(parser.finish())
            return [call for ev in events for call in ev.get("tool_calls", [])]

        for label, payload in (
            ("standard_args", {"name": "report_defect", "args": expected}),
            ("alias_params", {"name": "report_defect", "params": expected}),
            ("alias_input", {"name": "report_defect", "input": expected}),
            ("alias_tool_args", {"name": "report_defect", "tool_args": expected}),
            ("alias_kwargs_json_str", {"name": "report_defect", "kwargs": json.dumps(expected)}),
            ("flat_schema_keys", {"name": "report_defect", **expected}),
        ):
            frame = f"<|content_invoke_tool_json|>{json.dumps(payload)}<|end_message|>"
            for width in (1, 7, 999):
                with self.subTest(case=label, width=width):
                    calls = parse_with_tools(frame, width=width)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["function"]["name"], "report_defect")
                    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), expected)

        # Declared parameter literally named "input" must NOT be unwrapped as an alias wrapper.
        sum_frame = '<|content_invoke_tool_json|>{"name":"summarize","input":"hello"}<|end_message|>'
        sum_calls = parse_with_tools(sum_frame)
        self.assertEqual(len(sum_calls), 1)
        self.assertEqual(json.loads(sum_calls[0]["function"]["arguments"]), {"input": "hello"})

        # Genuine empty-arg call or unknown metadata key still yields {} cleanly.
        for empty_payload in ({"name": "report_defect"}, {"name": "report_defect", "index": 0}):
            calls = parse_with_tools(f"<|content_invoke_tool_json|>{json.dumps(empty_payload)}<|end_message|>")
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {})

    def test_lfm25_tagged_tool_call_name_and_argument_format_and_chunk_splits(self) -> None:
        """Wave GH: parse real LFM2.5-24B <|tool_call_name|>/<|tool_call_argument|> frames (d1f6aaec84)."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "report_defect",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string"},
                            "symbol": {"type": "string"},
                            "error_code": {"type": "string"},
                            "severity": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                        "required": ["file_path", "symbol", "error_code", "severity", "summary"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_status",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]
        expected_5 = {
            "file_path": "arcane/src/runtime/kv_ring_03.cpp",
            "symbol": "evict_oldest_slot_32k",
            "error_code": "ERR-32K-7419-ORBIT",
            "severity": "P1",
            "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp",
        }

        def parse_lfm(text: str, width: int = 999) -> tuple[list[dict], str, str | None]:
            parser = ToolCallParser("lfm3", "", tools)
            deltas: list[dict] = []
            for i in range(0, len(text), width):
                deltas.extend(parser.feed(text[i : i + width]))
            deltas.extend(parser.finish("stop"))
            calls = [c for d in deltas for c in d.get("tool_calls", [])]
            prose = "".join(d.get("content", "") for d in deltas)
            return calls, prose, parser.warning()

        # 1. Verbatim TurinD8 d1f6aaec84 32k_T3 frame across arbitrary streaming chunk widths
        live_32k_t3 = (
            "<|tool_call_start|>\n"
            "<|tool_call_name|>report_defect\n"
            '<|tool_call_argument|>{"file_path": "arcane/src/runtime/kv_ring_03.cpp", '
            '"symbol": "evict_oldest_slot_32k", "error_code": "ERR-32K-7419-ORBIT", '
            '"severity": "P1", "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp"}\n'
            "<|tool_call_end|>"
        )
        for width in (1, 3, 7, 17, 999):
            with self.subTest(live_32k_t3_width=width):
                calls, prose, warn = parse_lfm(live_32k_t3, width=width)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["function"]["name"], "report_defect")
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), expected_5)
                self.assertEqual(prose, "")
                self.assertIsNone(warn)

        # 2. Multi-call block with optional <|tool_call_index|>, zero-arg call, and tag literal inside JSON string
        multi_tagged = (
            "<|tool_call_start|>\n"
            "<|tool_call_index|>0\n"
            "<|tool_call_name|>get_status\n"
            "<|tool_call_index|>1\n"
            "<|tool_call_name|>report_defect\n"
            '<|tool_call_argument|>{"file_path":"a.cpp","symbol":"fn","error_code":"E1","severity":"P1","summary":"saw <|tool_call_name|> inside string"}\n'
            "<|tool_call_end|>"
        )
        calls_m, prose_m, warn_m = parse_lfm(multi_tagged, width=5)
        self.assertEqual(len(calls_m), 2)
        self.assertEqual(calls_m[0]["function"]["name"], "get_status")
        self.assertEqual(json.loads(calls_m[0]["function"]["arguments"]), {})
        self.assertEqual(calls_m[1]["function"]["name"], "report_defect")
        self.assertEqual(json.loads(calls_m[1]["function"]["arguments"])["summary"], "saw <|tool_call_name|> inside string")
        self.assertEqual(prose_m, "")
        self.assertIsNone(warn_m)

        # 3. Legacy [fn(key=lit)] and bare JSON LFM calls remain 100% compatible
        legacy_py = '<|tool_call_start|>[report_defect(file_path="a.cpp", symbol="fn", error_code="E1", severity="P1", summary="ok")]<|tool_call_end|>'
        calls_py, _, warn_py = parse_lfm(legacy_py, width=4)
        self.assertEqual(len(calls_py), 1)
        self.assertEqual(json.loads(calls_py[0]["function"]["arguments"])["file_path"], "a.cpp")
        self.assertIsNone(warn_py)

        # 4. Malformed tagged blocks (missing JSON after argument tag, non-dict JSON, bad JSON) fail closed to text
        for bad_label, bad_frame in (
            ("empty_arg_tag", "<|tool_call_start|><|tool_call_name|>report_defect<|tool_call_argument|><|tool_call_end|>"),
            ("array_arg", "<|tool_call_start|><|tool_call_name|>report_defect<|tool_call_argument|>[1,2]<|tool_call_end|>"),
            ("broken_json", '<|tool_call_start|><|tool_call_name|>report_defect<|tool_call_argument|>{"file_path":<|tool_call_end|>'),
            ("dspark_index_loop", "<|tool_call_start|>\n<|tool_call_index>0\n</|tool_call_end|>"),
        ):
            with self.subTest(bad_lfm=bad_label):
                calls_b, prose_b, warn_b = parse_lfm(bad_frame, width=7)
                self.assertEqual(calls_b, [])
                self.assertIn("tool_call", prose_b)
                if bad_label != "dspark_index_loop":
                    self.assertIsNotNone(warn_b)

