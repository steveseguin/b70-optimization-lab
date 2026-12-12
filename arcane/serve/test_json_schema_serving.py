"""Wave-17B structured output through real HTTP and a synthetic engine pipe."""
import json
import unittest
from unittest.mock import patch

import test_ollama_compat
from test_tool_calling import QUESTION, TOOLS
from test_worker_capabilities import worker_with_handshake
import universal_server as server


CHAT = "/v1/chat/completions"
COMPLETION = "/v1/completions"
OLLAMA = "/api/chat"
GENERATE = "/api/generate"
MESSAGES = "/v1/messages"
OBJECT = {"type": "json_object"}
SCHEMA = {
    "type": "object", "description": "Montréal\n東京",
    "properties": {"answer": {"type": ["string", "null"]}},
    "required": ["answer"], "additionalProperties": False,
}


def response_format(schema=SCHEMA, **kwargs):
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, **kwargs}}


def output_config(schema=SCHEMA, **kwargs):
    return {"format": {"type": "json_schema", "schema": schema, **kwargs}}


def events(raw):
    return [json.loads(line[6:]) for line in raw.splitlines()
            if line.startswith(b"data: ") and line != b"data: [DONE]"]


class JsonServingTest(unittest.TestCase):
    start = test_ollama_compat.OllamaCompatTests.start
    request = test_ollama_compat.OllamaCompatTests.request

    def setUp(self):
        self.engine = worker_with_handshake(b"@@CAP g2=1 sampling=1 json_schema=1\n",
                                            b"@@READY eos=91 eot=92 slots=1\n")
        self.engine._write_all = self.reply
        self.commands = []
        self.output = '{"answer":"été"}'
        self.terminal = "@@EOS 91\n@@DONE {count} 0 json_complete=1"
        self.reject = None
        self.prefill_error = None
        self.start(self.engine, dialect="generic_json", template="<|im_start|>assistant\\n<think>")
        self.engine.arch = "qwen35"

    def reply(self, wire):
        self.assertTrue(self.engine.lock.locked())
        self.assertFalse(self.engine._rx_buf, "prior transaction left unconsumed replies")
        for line in wire.decode("ascii").splitlines():
            self.commands.append(line)
            cmd, *args = line.split()
            if cmd == "J" and line != "J reset" and self.reject:
                answer = self.reject
            elif cmd in ("R", "S", "J"):
                answer = "@@OK"
            elif cmd == "TC":
                answer = "@@CHAT 93,91 12 13"
            elif cmd == "F":
                answer = self.prefill_error or f"@@FED {len(args)} 1 0 restored=1 eval={len(args) - 1}"
            elif cmd in ("G", "G2"):
                data = self.output.encode()
                answer = ("@@ERR needs_reset" if self.prefill_error else
                          "".join(f"@@TOK {b}\n" for b in data) + self.terminal.format(count=len(data)))
            elif cmd == "W":
                answer = "@@WTOK " + "65 " * int(args[0]) + "0.1"
            else:
                self.fail(f"Unexpected command {line!r}")
            self.engine._rx_buf.extend((answer + "\n").encode())

    def post(self, path, status=200, **fields):
        payload = {"prompt": "Hello"} if path in (GENERATE, COMPLETION) else {"messages": QUESTION}
        code, headers, raw = self.request("POST", path, {**payload, "max_tokens": 128, "stream": False, **fields})
        self.assertEqual(code, status, raw)
        if status == 400:
            self.assertEqual(headers.get_content_type(), "application/json")
            err = json.loads(raw)["error"]
            if path in (OLLAMA, GENERATE):
                self.assertIsInstance(err, str)
            else:
                self.assertEqual(err["type"], "invalid_request_error")
        return raw

    def command(self, name):
        return next(line for line in reversed(self.commands) if line.startswith(name + " "))

    def stops(self, generate="G2"):
        command = self.command("J")
        ids = list(map(int, command.split(" stops=")[1].split(",")))
        self.assertEqual(ids, list(map(int, self.command(generate).split()[2:])))
        self.assertEqual(len(set(ids)), len(ids))
        return ids

    def test_capability_requires_exact_advertisement(self):
        for cap, expected in ((b"", False), (b"0", False), (b"true", False), (b"1", True)):
            with self.subTest(cap=cap):
                worker = worker_with_handshake(*([b"@@CAP json_schema=" + cap + b"\n"] if cap else []))
                self.assertIs(worker.supports_json_schema, expected)
                health = server._health_capabilities(worker.capabilities)
                if cap:
                    self.assertIs(health["json_schema"], expected)
                else:
                    self.assertNotIn("json_schema", health)
        self.engine.supports_json_schema = False
        self.engine.arch = "gemma4"
        for path, fields in ((CHAT, {"response_format": OBJECT}), (COMPLETION, {"response_format": response_format()}),
                             (OLLAMA, {"format": "json"}), (GENERATE, {"format": SCHEMA}),
                             (MESSAGES, {"output_config": output_config()})):
            with self.subTest(path=path):
                self.assertIn(b"json_schema=1", self.post(path, 400, stream=True, **fields))
        self.assertEqual(self.pool.primary.requests_total, 0)
        self.assertEqual(self.commands, [])

    def test_schema_round_trip_all_apis(self):
        for index, (path, fields) in enumerate((
            (CHAT, {"response_format": response_format(strict=True)}),
            (COMPLETION, {"response_format": response_format()}),
            (OLLAMA, {"format": SCHEMA}), (GENERATE, {"format": SCHEMA}),
            (MESSAGES, {"output_config": output_config()}),
        )):
            with self.subTest(path=path):
                self.commands.clear()
                doc = json.loads(self.post(path, stop_token_ids=[index, 91, index], **fields))
                if path == CHAT:
                    text = doc["choices"][0]["message"]["content"]
                elif path == COMPLETION:
                    text = doc["choices"][0]["text"]
                elif path == MESSAGES:
                    self.assertEqual(doc["stop_reason"], "end_turn")
                    text = doc["content"][0]["text"]
                elif path == GENERATE:
                    text = doc["response"]
                else:
                    text = doc["message"]["content"]
                self.assertEqual(text, self.output)
                self.assertTrue(self.command("J").startswith("J schema_hex "))
                self.assertEqual(json.loads(bytes.fromhex(self.command("J").split()[2])), SCHEMA)
                specials = self.tokenizer.special
                self.assertEqual(self.stops(), [index, 91, 92, specials["<|im_end|>"], specials["<|endoftext|>"]])

    def test_object_stream_both_ollama_routes_and_legacy_g(self):
        self.engine.has_g2 = False
        for i, path in enumerate((OLLAMA, GENERATE)):
            with self.subTest(path=path):
                raw = self.post(path, format="json", stream=True, options={"stop_token_ids": [i]})
                rows = [json.loads(line) for line in raw.splitlines()]
                self.assertEqual(rows[-1]["done_reason"], "stop")
                text = "".join(r["response"] if path == GENERATE else r["message"]["content"] for r in rows)
                self.assertEqual(text, self.output)
                self.assertTrue(self.command("J").startswith("J json_object stops="))
                self.assertEqual(self.stops("G")[0], i)

    def test_missing_ready_eot_uses_checkpoint_and_no_ids_omits_stops(self):
        self.engine.eot_id = -1
        with patch.object(server, "_gguf_metadata", return_value={"tokenizer.ggml.eot_token_id": 88}):
            self.start(self.engine)
        self.post(COMPLETION, response_format=OBJECT)
        self.assertEqual(self.stops()[:2], [91, 88])
        self.engine.generate_with_reason([1], 128, [], lambda _: None, json_cmd=b"J json_object")
        self.assertEqual(self.command("J"), "J json_object")
        self.assertEqual(self.command("G2"), "G2 128")

    def test_safetensors_endoftext_overrides_generation_config(self):
        with (patch.object(server.Path, "is_dir", return_value=True),
              patch.object(server.Path, "is_file", return_value=False),
              patch.object(server.Path, "read_text", return_value='{"eos_token_id":[1,2]}')):
            self.assertEqual(server._checkpoint_eot_id("model"), 2)
        config = {"added_tokens_decoder": {"42": {"content": "<|endoftext|>"}}}
        with (patch.object(server.Path, "is_dir", return_value=True),
              patch.object(server.Path, "is_file", return_value=True),
              patch.object(server.Path, "read_text", return_value=json.dumps(config))):
            self.assertEqual(server._checkpoint_eot_id("model"), 42)

    def test_command_cache_reconfigures_for_new_stops_and_resets_before_text(self):
        for stop in (10, 10, 11):
            self.post(COMPLETION, response_format=OBJECT, stop_token_ids=[stop], temperature=0.6, seed=7)
        self.post(COMPLETION, response_format={"type": "text"})
        self.post(COMPLETION)
        self.assertEqual([c.split()[0] for c in self.commands],
                         "R J S F G2 R S F G2 R J S F G2 R J S F G2 R F G2".split())
        self.assertEqual(self.commands[15:17], ["J reset", "S reset"])
        self.assertTrue(self.commands[1].startswith("J json_object stops=10,"))
        self.assertTrue(self.commands[10].startswith("J json_object stops=11,"))

    def test_schema_subset_and_literals(self):
        schema = {"type": "array", "items": {"anyOf": [
            {"enum": [{"$ref": "literal"}, None]}, {"oneOf": [{"const": "yes"}, {"type": "integer"}]},
            {"type": "object", "properties": {"pattern": True, "no": False}},
        ]}, "examples": [{"allOf": "metadata"}]}
        cmd = server._parse_structured_output({"format": schema}, ollama=True)
        self.assertEqual(json.loads(bytes.fromhex(cmd.split()[2].decode())), schema)

    def test_invalid_schemas_and_formats_fail_before_routing(self):
        for schema in (None, True, "bad", [], {}, {"description": "only metadata"}, {"type": "date"},
                       {"type": ["integer", "integer"]}, {"type": []}, {"properties": []},
                       {"properties": {"x": {"pattern": "x"}}}, {"additionalProperties": {}},
                       {"required": ["x", "x"]}, {"required": "x"}, {"enum": []}, {"oneOf": []},
                       {"items": [{"type": "string"}]}, {"anyOf": [{"minimum": 0}]}, {"$ref": "#"}):
            with self.subTest(schema=schema):
                self.post(CHAT, 400, response_format=response_format(schema), stream=True)
        for path, fields in (
            (COMPLETION, {"response_format": response_format(strict=False)}),
            (CHAT, {"response_format": response_format(strict="false")}),
            (CHAT, {"response_format": response_format(name="  ")}),
            (CHAT, {"response_format": {"type": "json_schema", "json_schema": []}}),
            (OLLAMA, {"format": {}}), (GENERATE, {"format": ["json"]}),
            (GENERATE, {"format": {"type": "string", "minLength": 1}}),
            (MESSAGES, {"output_config": output_config(strict=False)}),
            (MESSAGES, {"output_config": {"format": OBJECT}}),
            (MESSAGES, {"output_config": {"unknown": 1}}), (MESSAGES, {"output_config": "json"}),
        ):
            with self.subTest(path=path, fields=fields):
                self.post(path, 400, stream=True, **fields)
        self.assertEqual(self.pool.primary.requests_total, 0)
        self.assertEqual(self.commands, [])

    def test_worker_rejection_precedes_stream_or_prefill_and_recovers(self):
        impossible = {"type": "integer", "const": "bad"}
        for path, fields in (
            (CHAT, {"response_format": response_format(impossible)}),
            (COMPLETION, {"response_format": response_format(impossible), "max_tokens": 0}),
            (GENERATE, {"format": impossible}), (MESSAGES, {"output_config": output_config(impossible)}),
        ):
            with self.subTest(path=path):
                self.commands.clear()
                self.reject = "@@ERR bad_request unsatisfiable schema"
                raw = self.post(path, 400, stream=True, **fields)
                self.assertIn(b"unsatisfiable schema", raw)
                self.assertEqual([c.split()[0] for c in self.commands], ["R", "J", "R", "J"])
                self.assertEqual(self.commands[-1], "J reset")
                self.reject = None
                self.post(COMPLETION)
                self.assertEqual(self.commands[4], "R")
                self.assertFalse(self.engine._rx_buf)

    def test_prefill_dead_end_drains_pipelined_generation(self):
        self.prefill_error = "@@ERR json_dead_end"
        self.assertIn(b"json_dead_end", self.post(CHAT, 400, response_format=OBJECT, stream=True))
        self.assertFalse(self.engine._rx_buf)
        self.prefill_error = None
        self.post(CHAT)
        self.assertEqual(self.command("J"), "J reset")

    def test_explicit_thinking_is_rejected_even_for_nonthinking_models(self):
        self.engine.arch = "llama"
        for fields in ({"enable_thinking": True}, {"thinking": {"type": "enabled"}},
                       {"chat_template_kwargs": {"enable_thinking": "true"}},
                       {"chat_template_kwargs": {"reasoning_effort": "low"}},
                       {"reasoning_effort": 0.9}, {"reasoning": {"effort": "high"}}):
            with self.subTest(fields=fields):
                self.assertIn(b"thinking", self.post(CHAT, 400, response_format=OBJECT, stream=True, **fields))
        self.post(COMPLETION, 400, response_format=OBJECT, reasoning_effort="high")
        self.post(OLLAMA, 400, format="json", think="medium")
        self.post(GENERATE, 400, format=SCHEMA, think=True)
        for kind in ("enabled", "adaptive"):
            self.post(MESSAGES, 400, output_config=output_config(), thinking={"type": kind})
        self.assertEqual(self.commands, [])

    def test_thinking_off_and_lfm2_forced_open_closed_in_prompt(self):
        for arch in ("qwen35", "qwen4exp"):
            self.engine.arch = arch
            self.post(CHAT, response_format=OBJECT, enable_thinking="false", reasoning_effort="off")
            self.assertIn(str(self.tokenizer.special["</think>"]), self.command("F").split())
        self.engine.arch = "lfm2moe"
        self.engine.native_text_chat = "lfm2"
        for stream in (False, True):
            raw = self.post(CHAT, response_format=OBJECT, stream=stream)
            self.assertNotIn(b"reasoning_content", raw)
            self.assertTrue(self.command("TC").startswith("TC 0 "))
            self.assertEqual(self.command("F"), f'F 12 13 {self.tokenizer.special["</think>"]} 10')
            self.assertEqual(self.stops(), [93, 91, 92])
            text = ("".join(e["choices"][0]["delta"].get("content", "") for e in events(raw)) if stream
                    else json.loads(raw)["choices"][0]["message"]["content"])
            self.assertEqual(text, self.output)
        self.post(CHAT)
        self.assertTrue(self.command("TC").startswith("TC 1 "))
        self.assertEqual(self.command("F"), "F 12 13")

    def test_inkling_default_and_marker_literals(self):
        self.engine.arch = "inkling2"
        self.output = '{"answer":"<|content_thinking|>literal<|end_message|>"}'
        for stream in (False, True):
            raw = self.post(CHAT, response_format=OBJECT, stream=stream)
            prompt = bytes(int(i) for i in self.command("F").split()[1:] if int(i) < 256)
            self.assertIn(b"Thinking effort level: 0Weather", prompt)
            self.assertNotIn(b"reasoning_content", raw)
            text = ("".join(e["choices"][0]["delta"].get("content", "") for e in events(raw)) if stream
                    else json.loads(raw)["choices"][0]["message"]["content"])
            self.assertEqual(text, self.output)

    def test_incomplete_json_stays_content_across_apis_even_with_tools(self):
        self.output = '{"name":"weather","arguments":{}'
        self.terminal = "@@DONE {count} 0 json_complete=0"
        for stream in (False, True):
            raw = self.post(CHAT, response_format=OBJECT, tools=TOOLS, stream=stream)
            self.assertNotIn(b"tool_calls", raw)
            self.assertNotIn(b"warning", raw)
            if stream:
                choices = [e["choices"][0] for e in events(raw)]
                text = "".join(c["delta"].get("content", "") for c in choices)
                choice = choices[-1]
            else:
                choice = json.loads(raw)["choices"][0]
                text = choice["message"]["content"]
            self.assertEqual((text, choice["finish_reason"]), (self.output, "length"))
        doc = json.loads(self.post(GENERATE, format="json"))
        self.assertEqual((doc["response"], doc["done_reason"]), (self.output, "length"))
        rows = events(self.post(MESSAGES, output_config=output_config(), stream=True))
        self.assertEqual(rows[-2]["delta"]["stop_reason"], "max_tokens")
        self.output += "}"
        self.terminal = "@@DONE {count} 0 reason=context json_complete=1"
        doc = json.loads(self.post(COMPLETION, response_format=OBJECT))
        self.assertEqual(doc["choices"][0]["finish_reason"], "length")
        doc = json.loads(self.post(MESSAGES, output_config=output_config(), stop_sequences=["weather"]))
        self.assertEqual(doc["stop_reason"], "stop_sequence")
        self.assertEqual(doc["content"][0]["text"], '{"name":"')

    def test_scheduler_http_rejects_before_stream_and_uses_native_prefill(self):
        self.engine.slots = 2
        sched = server.ContinuousBatchScheduler(self.engine)
        self.addCleanup(sched.close)
        self.pool.primary.scheduler = sched
        self.reject = "@@ERR bad_sampling unsupported"
        self.post(GENERATE, 400, format="json", stream=True)
        self.assertEqual(self.commands[-2:], ["R", "J reset"])
        self.reject = None
        doc = json.loads(self.post(CHAT, response_format=OBJECT, tools=TOOLS))
        self.assertEqual(doc["usage"]["prompt_tokens_details"]["cached_tokens"], 1)
        self.assertEqual(doc["choices"][0]["message"], {"role": "assistant", "content": self.output})
        self.assertFalse(any(c.startswith("W") for c in self.commands))

    def test_wide_slots_drain_and_resume_after_json_and_sampling(self):
        self.engine.slots = 2
        sched = server.ContinuousBatchScheduler(self.engine)
        self.addCleanup(sched.close)
        sample = server._sampling_command({"temperature": 0.7, "seed": 1})
        with sched._cond:
            before = sched.submit([1, 2], 2, [])
            constrained = sched.submit([3], 32, [93, 91, 93], json_cmd=b"J json_object", sampling=sample)
            again = sched.submit([4], 32, [91, 93], json_cmd=b"J json_object")
            after = sched.submit([5], 1, [])
        for req in (before, constrained, again, after):
            while True:
                kind, value = req.out_queue.get(timeout=2)
                if kind == "err":
                    raise value
                if kind == "done":
                    break
        self.assertEqual([c.split()[0] for c in self.commands],
                         "W W W R J S F G2 R S F G2 R J W".split())
        self.assertEqual(self.commands[4], "J json_object stops=91,93")
        self.assertEqual(self.commands[7], "G2 32 91 93")
        self.assertEqual(self.commands[9], "S reset")
        self.assertEqual(self.commands[-2], "J reset")


if __name__ == "__main__":
    unittest.main()
