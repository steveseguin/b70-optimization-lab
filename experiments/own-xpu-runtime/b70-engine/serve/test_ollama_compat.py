"""Exercise the Ollama wire format against Arcane's CPU-only worker fixtures."""
import contextlib
import datetime
import http.client
import json
import threading
import unittest

import universal_server as server
from test_sampling import SamplingPipe
from test_tool_calling import QUESTION, TOOLS, Tokenizer
from test_vision_routing import DATA_URL, PIXELS, ImagePipe
from test_worker_capabilities import worker_with_handshake


class OllamaCompatTests(unittest.TestCase):
    def start(self, engine=None, dialect="off", template="", model="fixture"):
        if engine is None:
            engine = worker_with_handshake(b"@@CAP vision=1 sampling=1 g2=1\n")
        engine.arch = "llama"
        self.tokenizer = Tokenizer()
        self.pool = server.ReplicaPool([server.ReplicaWorker(0, "0", engine, None)])
        handler = server.make_http_handler(self.pool, self.tokenizer, "test", model, ["0"], 0,
                                           tool_dialect=dialect, chat_template=template)
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = httpd.server_port
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(httpd.shutdown)
        return engine

    def request(self, method, path, payload=None, *, request_id=None):
        headers = {"Content-Type": "application/json", "Origin": "http://localhost:3000"}
        if request_id is not None:
            headers["X-Request-Id"] = request_id
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)) as conn:
            conn.request(method, path, json.dumps(payload) if payload is not None else None, headers)
            with conn.getresponse() as resp:
                return resp.status, resp.headers, resp.read()

    def test_cors_and_preflight_cover_success_and_error_routes(self):
        self.start()
        for method, path, expected in [("OPTIONS", "/api/chat", 204), ("OPTIONS", "/unknown", 204),
                                       ("GET", "/v1/models", 200), ("GET", "/missing", 404)]:
            with self.subTest(method=method, path=path):
                status, headers, data = self.request(method, path)
                self.assertEqual(status, expected)
                self.assertEqual(headers.get_all("Access-Control-Allow-Origin"), ["*"])
                self.assertEqual(headers["Access-Control-Allow-Methods"], "GET, POST, OPTIONS")
                self.assertEqual(headers["Access-Control-Allow-Headers"], "Content-Type, Authorization")
                if method == "OPTIONS":
                    self.assertEqual(data, b"")

    def test_discovery_and_capabilities_follow_health(self):
        for dialect, cap, expected in [("off", b"vision=0", ["completion"]),
                                       ("auto", b"vision=1", ["completion", "tools", "vision"])]:
            with self.subTest(dialect=dialect):
                engine = worker_with_handshake(b"@@CAP " + cap + b"\n")
                self.start(engine, dialect, "<tool_call>")
                status, _, data = self.request("GET", "/api/version")
                self.assertEqual((status, json.loads(data)), (200, {"version": "0.5.0-arcane"}))
                status, _, data = self.request("GET", "/api/tags")
                self.assertEqual(status, 200)
                tag, = json.loads(data)["models"]
                self.assertEqual((tag["name"], tag["model"], tag["size"], tag["digest"]),
                                 ("fixture", "fixture", 0, ""))
                self.assertIsNotNone(datetime.datetime.fromisoformat(tag["modified_at"].replace("Z", "+00:00")).tzinfo)
                self.assertEqual((tag["details"]["family"], tag["details"]["format"]), ("llama", "gguf"))
                status, _, data = self.request("POST", "/api/show", {"model": tag["name"]})
                self.assertEqual(status, 200, data)
                show = json.loads(data)
                self.assertEqual(show["details"], tag["details"])
                self.assertCountEqual(show["capabilities"], expected)
                for key in ("modelfile", "template", "parameters"):
                    self.assertIsInstance(show[key], str)

    def test_model_lookup_accepts_latest_and_rejects_unknown_models(self):
        for actual, alias in (("fixture:latest", "fixture"), ("fixture", "fixture:latest")):
            with self.subTest(actual=actual):
                self.start(model=actual)
                self.assertEqual(self.request("POST", "/api/show", {"name": alias})[0], 200)
                for path in ("/api/show", "/api/chat"):
                    code, _, data = self.request("POST", path, {"model": "missing"})
                    self.assertEqual(code, 404)
                    self.assertIn("missing", json.loads(data)["error"])
                self.assertEqual(self.pool.primary.requests_total, 0)

    def test_base64_image_uses_existing_vision_registration(self):
        engine = self.start(ImagePipe({"vision": "1"}))
        status, _, data = self.request("POST", "/api/chat", {
            "model": "fixture", "stream": False, "messages": [
                {"role": "user", "content": "Describe", "images": [DATA_URL.partition(",")[2]]}]})
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["message"]["content"], "A")
        (width, height, path, pixels), = engine.images
        self.assertEqual((width, height, pixels), ("2", "1", PIXELS))
        self.assertFalse(path.exists())
        self.assertIn(9002, engine.prompts[0])

    def test_chat_options_reach_sampling_pipe_and_stop_filter(self):
        pipe = self.start(SamplingPipe())
        self.tokenizer.piece_bytes = lambda tid: b"answer.END"
        options = dict(temperature=.7, top_p=.8, top_k=20, min_p=.2, repeat_penalty=1.1,
                       repeat_last_n=16, seed=0, num_predict=1)
        req = dict(model="fixture", messages=QUESTION, stream=False, options=options)
        for stop, content, reason in [(None, "answer.END", "length"), ([".END"], "answer", "stop")]:
            with self.subTest(stop=stop):
                status, headers, raw = self.request("POST", "/api/chat", {**req, "options": {**options, "stop": stop}})
                self.assertEqual(status, 200, raw)
                self.assertEqual(headers.get_content_type(), "application/json")
                doc = json.loads(raw)
                self.assertEqual(doc["message"], {"role": "assistant", "content": content})
                self.assertEqual((doc["model"], doc["done"], doc["done_reason"], doc["eval_count"]),
                                 ("fixture", True, reason, 1))
                self.assertGreater(doc["prompt_eval_count"], 0)
                self.assertIsNotNone(datetime.datetime.fromisoformat(doc["created_at"].replace("Z", "+00:00")).tzinfo)
                self.assertEqual(pipe.commands[-3],
                                 "S temp=0.7 top_p=0.8 top_k=20 min_p=0.2 rep=1.1 rep_n=16 seed=0")
                self.assertEqual(pipe.commands[-1].split()[:2], ["G2", "1"])

    def test_chat_default_stream_delivers_ndjson_before_generation_finishes(self):
        engine = self.start()
        resume = threading.Event()

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            for value in b"Hi":
                on_token(value)
                on_flush()
                if value == ord("H"):
                    resume.wait(4)
            return 2, "stop"

        engine.generate_with_reason = generate
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)) as conn:
            conn.request("POST", "/api/chat", json.dumps({"model": "fixture", "messages": QUESTION}))
            with conn.getresponse() as response:
                try:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.headers.get_content_type(), "application/x-ndjson")
                    self.assertEqual(response.headers["Access-Control-Allow-Origin"], "*")
                    first = json.loads(response.readline())
                    self.assertFalse(first["done"])
                    self.assertEqual(first["message"], {"role": "assistant", "content": "H"})
                finally:
                    resume.set()
                rest = [json.loads(line) for line in response]
                self.assertEqual("".join(row["message"]["content"] for row in rest), "i")
                self.assertEqual([row["done"] for row in rest], [False, True])
                self.assertEqual(rest[-1]["done_reason"], "stop")
                self.assertEqual(rest[-1]["eval_count"], 2)
                self.assertGreater(rest[-1]["prompt_eval_count"], 0)

    def test_structured_output_requests_are_rejected_before_generation(self):
        engine = self.start()

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            for value in b"Plain answer":
                on_token(value)
                if on_flush:
                    on_flush()
            return 12, "stop"

        engine.generate_with_reason = generate
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        cases = [
            ("/api/chat", "messages", QUESTION, {"format": "json"}, "format"),
            ("/api/chat", "messages", QUESTION, {"format": schema}, "format"),
            ("/v1/chat/completions", "messages", QUESTION, {"response_format": {"type": "json_object"}}, "response_format"),
            ("/v1/chat/completions", "messages", QUESTION, {"response_format": {
                "type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}, "response_format"),
            ("/v1/completions", "prompt", "Answer", {"response_format": {"type": "json_object"}}, "response_format"),
        ]
        for path, key, value, setting, field in cases:
            for stream in (False, True):
                with self.subTest(path=path, setting=setting, stream=stream):
                    status, headers, raw = self.request("POST", path, {
                        "model": "fixture", key: value, "stream": stream, **setting}, request_id="format-test")
                    self.assertEqual(status, 400, raw)
                    self.assertEqual(headers.get_content_type(), "application/json")
                    self.assertEqual(headers["X-Request-Id"], "format-test")
                    err = json.loads(raw)["error"]
                    if path == "/api/chat":
                        self.assertIsInstance(err, str)
                        self.assertIn(field, err)
                    else:
                        self.assertEqual(err["type"], "invalid_request_error")
                        self.assertIn(field, err["message"])
        self.assertEqual(self.pool.primary.requests_total, 0)

    def test_text_output_controls_keep_existing_behavior(self):
        engine = self.start()

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            on_token(ord("A"))
            if on_flush:
                on_flush()
            return 1, "stop"

        engine.generate_with_reason = generate
        for path, key, setting in (("/api/chat", "format", None), ("/api/chat", "format", ""),
                                   ("/v1/chat/completions", "response_format", None),
                                   ("/v1/chat/completions", "response_format", {"type": "text"})):
            with self.subTest(path=path, setting=setting):
                status, _, raw = self.request("POST", path, {
                    "model": "fixture", "messages": QUESTION, "stream": False, key: setting})
                self.assertEqual(status, 200, raw)
                doc = json.loads(raw)
                msg = doc["message"] if path == "/api/chat" else doc["choices"][0]["message"]
                self.assertEqual(msg["content"], "A")

    def test_tool_calls_stream_and_nonstream_use_object_arguments(self):
        engine = self.start(dialect="auto", template="<tool_call>")
        output = 'Checking.<tool_call>{"name":"weather","arguments":{"city":"Montréal"}}</tool_call>'.encode()

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            self.assertIn("weather", bytes(i for i in ids if i < 256).decode())
            for tid in output:
                on_token(tid)
                if on_flush:
                    on_flush()
            return len(output), "stop"

        engine.generate_with_reason = generate
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, raw = self.request("POST", "/api/chat", {
                    "model": "fixture", "messages": QUESTION, "tools": TOOLS, "stream": stream})
                self.assertEqual(status, 200, raw)
                rows = [json.loads(line) for line in raw.splitlines()] if stream else [json.loads(raw)]
                self.assertEqual("".join(row["message"]["content"] for row in rows), "Checking.")
                last = rows[-1]
                self.assertTrue(last["done"])
                self.assertEqual(last["done_reason"], "stop")
                call, = last["message"]["tool_calls"]
                self.assertEqual(call["function"]["name"], "weather")
                self.assertEqual(call["function"]["arguments"], {"city": "Montréal"})

    def test_named_tool_results_round_trip_without_openai_ids(self):
        engine = self.start(dialect="auto", template="<tool_call>")
        prompts = []

        def generate(ids, limit, stops, on_token, **kwargs):
            prompts.append(bytes(i for i in ids if i < 256).decode())
            if len(prompts) == 1:
                reply = b''.join(b'<tool_call>{"name":"' + name + b'","arguments":{}}</tool_call>'
                                 for name in (b"weather", b"clock"))
            else:
                reply = b"Sunny at noon."
            for tid in reply:
                on_token(tid)
            return len(reply), "stop"

        engine.generate_with_reason = generate
        req = {"model": "fixture", "stream": False, "messages": QUESTION, "tools": TOOLS}
        code, _, raw = self.request("POST", "/api/chat", req)
        self.assertEqual(code, 200, raw)
        message = json.loads(raw)["message"]
        self.assertEqual([c["function"]["name"] for c in message["tool_calls"]], ["weather", "clock"])
        followup = [*QUESTION, message, {"role": "tool", "tool_name": "clock", "content": "noon"},
                    {"role": "tool", "tool_name": "weather", "content": "sunny"}]
        code, _, raw = self.request("POST", "/api/chat", {**req, "messages": followup})
        self.assertEqual(code, 200, raw)
        self.assertEqual(json.loads(raw)["message"]["content"], "Sunny at noon.")
        self.assertIn('"name":"clock"', prompts[1])
        self.assertIn('"name":"weather"', prompts[1])
        self.assertLess(prompts[1].index("noon"), prompts[1].index("sunny"))

    def test_invalid_options_return_json_before_generation(self):
        pipe = self.start(SamplingPipe())
        released = threading.Event()
        original_release = self.pool.release

        def release(replica, gen_tokens=0):
            original_release(replica, gen_tokens)
            released.set()

        self.pool.release = release
        for options in ([], {"top_p": 2}, {"stop": [1]}):
            with self.subTest(options=options):
                released.clear()
                before = self.pool.primary.requests_total
                status, headers, raw = self.request("POST", "/api/chat", {
                    "model": "fixture", "messages": QUESTION, "options": options})
                self.assertEqual(status, 400, raw)
                self.assertEqual(headers.get_content_type(), "application/json")
                self.assertIsInstance(json.loads(raw)["error"], str)
                self.assertEqual(pipe.commands, [])
                # An HTTP error can arrive before the handler's finally block.
                if self.pool.primary.requests_total != before:
                    self.assertTrue(released.wait(2), "Replica was not released after the HTTP error")
                self.assertEqual(self.pool.primary.in_flight, 0)
