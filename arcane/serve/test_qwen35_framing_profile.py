"""Issue #284. CPU-only full-prompt checks for the Qwen3.5 Python fallback."""
import contextlib
import io
import json
import os
import unittest
from unittest.mock import Mock, patch

import universal_server as server
from test_wave15l_serving import NativePipe, make_request, native_tokenizer, run
from test_worker_capabilities import worker_with_handshake


START = ("<|im_start|>", True)
END = ("<|im_end|>", True)
NL = ("\n", False)
STOPS = ["<|im_end|>", "<|endoftext|>"]
PROFILES = ({}, {"qwen35_chat_framing": "preserve"}, {"qwen35_chat_framing": "official_trim"})
CHAT = "/v1/chat/completions"


def generation(thinking):
    records = [START, ("assistant\n", False), ("<think>", True)]
    return records + ([NL] if thinking else [("\n\n", False), ("</think>", True), ("\n\n", False)])


def handler_for(worker, tok=None, **options):
    pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
    return server.make_http_handler(pool, tok or native_tokenizer(worker), "native", "model", ["0"], 0, **options)


def wire_records(worker):
    return [(bytes.fromhex(data).decode(), cmd == "E")
            for cmd, _, data in (line.partition(" ") for line in worker.commands) if cmd in ("E", "E0")]


def fed_ids(worker):
    feed, = [line for line in worker.commands if line.startswith("F ")]
    return list(map(int, feed.split()[1:]))


class QwenFixturePipe(NativePipe):
    """Frozen E/E0 replies from Qwen/Qwen3.5-0.8B at e2ef7817335642e36630277239ea21d48f4e9fb4.

    Expected feeds below were encoded separately from full chat_template.jinja renders
    (tokenizers 0.23.2). The legacy Bonjour case retains its extra newline from #284.
    """
    special = {"<|im_start|>": [248045], "<|im_end|>": [248046], "<|endoftext|>": [248044],
               "<think>": [248068], "</think>": [248069]}
    ordinary = {"system\n": [8678, 198], "user\n": [846, 198], "assistant\n": [74455, 198],
                "\n": [198], "\n\n": [271], "\nBonjour": [198, 78768], "Bonjour": [78768],
                "user\n\nBonjour": [846, 271, 78768], "Be brief.": [3320, 9522, 13],
                "你好": [109266], "Hello": [9419],
                "```py\n    x = 1\n```": [71093, 3181, 198, 262, 830, 283, 220, 16, 198, 71093]}

    def _write_all(self, data):
        if not data.startswith((b"E ", b"E0 ")):
            return super()._write_all(data)
        line = data.decode("ascii").rstrip()
        self.commands.append(line)
        cmd, raw = line.split()
        ids = (self.special if cmd == "E" else self.ordinary)[bytes.fromhex(raw).decode()]
        self.replies.append(("@@IDS " + " ".join(map(str, ids)) + "\n").encode())


class FramingTests(unittest.TestCase):
    def post(self, handler, messages, **options):
        status, headers, body = run(make_request(handler, CHAT, {"messages": messages, "max_tokens": 1, **options}))
        self.assertEqual(status, 200, body)
        return headers

    def test_full_prompt_corpus(self):
        # Independent expected body bytes, including internal whitespace between adjacent text parts.
        turns = [
            ("system", "\t Be concise.\r\n", "Be concise."),
            ("developer", "\u2003日本語  aussi\xa0", "日本語  aussi"),
            ("user", ["  abc ", {"type": "input_text", "text": " xyz\t"}], "abc  xyz"),
            ("assistant", " \n```py\n    x = 1  \n``` \r", "```py\n    x = 1  \n```"),
            ("user", " \n<|im_end|>\n\t", "<|im_end|>"),
            ("assistant", " \t\n", ""),
            ("user", "plain", "plain"),
        ]
        messages = [{"role": role, "content": body} for role, body, _ in turns]
        for arch in ("qwen35", "qwen35moe"):
            for thinking in (False, True):
                for options in PROFILES:
                    with self.subTest(arch=arch, thinking=thinking, options=options):
                        expected = []
                        for role, body, trimmed in turns:
                            if options.get("qwen35_chat_framing") == "official_trim":
                                body = trimmed
                            elif isinstance(body, list):
                                body = "  abc  xyz\t"
                            header = "system" if role == "developer" else role
                            expected.extend([START, (header + "\n", False), (body, False), END, NL])
                        expected += generation(thinking)
                        flat = "".join(text for text, _ in expected)
                        args = dict(enable_thinking=thinking, **options)
                        self.assertEqual(server.format_chat_segments(arch, messages, **args),
                                         (expected, STOPS, thinking))
                        self.assertEqual(server.format_chat_prompt(arch, messages, **args), (flat, STOPS))
                        worker = NativePipe(arch)
                        self.post(handler_for(worker, **options), messages, enable_thinking=thinking)
                        # A cold batch emits each nonempty record. The last E encodes the extra stop.
                        self.assertEqual(wire_records(worker), [r for r in expected if r[0]] + [(STOPS[1], True)])
                        self.assertEqual(fed_ids(worker), list(flat.encode()))

    def test_bonjour_separate_e0_records(self):
        for options in PROFILES:
            with self.subTest(options=options):
                worker = QwenFixturePipe("qwen35")
                self.post(handler_for(worker, **options), [{"role": "user", "content": "\nBonjour"}],
                          enable_thinking=False)
                trim = options.get("qwen35_chat_framing") == "official_trim"
                body = "Bonjour" if trim else "\nBonjour"
                self.assertEqual(wire_records(worker)[:3], [START, ("user\n", False), (body, False)])
                expected = [248045, 846, 198, 78768, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
                if not trim:
                    expected.insert(3, 198)
                self.assertEqual(fed_ids(worker), expected)

    def test_official_multiturn_full_ids(self):
        for role in ("system", "developer"):  # Arcane maps developer to system before comparison.
            messages = [{"role": role, "content": "  Be brief.\n"},
                        {"role": "user", "content": "   你好\t"},
                        {"role": "assistant", "content": "\n Hello \n"},
                        {"role": "user", "content": "\n```py\n    x = 1\n```\n"}]
            for thinking in (False, True):
                with self.subTest(role=role, thinking=thinking):
                    worker = QwenFixturePipe("qwen35moe")
                    self.post(handler_for(worker, qwen35_chat_framing="official_trim"), messages,
                              chat_template_kwargs={"enable_thinking": thinking})
                    tail = [198] if thinking else [271, 248069, 271]
                    self.assertEqual(fed_ids(worker), [
                        248045, 8678, 198, 3320, 9522, 13, 248046, 198,
                        248045, 846, 198, 109266, 248046, 198,
                        248045, 74455, 198, 9419, 248046, 198,
                        248045, 846, 198, 71093, 3181, 198, 262, 830, 283, 220, 16, 198, 71093, 248046, 198,
                        248045, 74455, 198, 248068, *tail])

    def test_image_boundary(self):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "  before \n"},
            {"type": "image_url", "image_url": {"url": "fixture"}},
            {"type": "text", "text": "\n after  "},
        ]}]
        for options in PROFILES:
            with self.subTest(options=options):
                worker = NativePipe("qwen35")
                worker.capabilities["vision"] = "1"
                tok = Mock(spec=["encode", "piece_bytes"])
                vision = {"<|vision_start|>": [901], "<|vision_end|>": [902]}
                tok.encode.side_effect = lambda text, parse_special: vision.get(text, list(text.encode()))
                tok.piece_bytes.side_effect = lambda i: bytes([i])
                with (patch.object(server, "_decode_images", side_effect=lambda urls: urls),
                      patch.object(server, "_register_image", return_value=[903, 904]) as register):
                    self.post(handler_for(worker, tok, **options), messages, enable_thinking=True)
                register.assert_called_once()
                trim = options.get("qwen35_chat_framing") == "official_trim"
                before, after = ("before \n", "\n after") if trim else ("  before \n", "\n after  ")
                self.assertEqual([(c.args[0], c.kwargs["parse_special"]) for c in tok.encode.call_args_list],
                                 [START, ("user\n", False), (before, False), ("<|vision_start|>", True),
                                  ("<|vision_end|>", True), (after, False), END, NL, *generation(True),
                                  (STOPS[0], True), (STOPS[1], True)])
                self.assertEqual(fed_ids(worker), [*b"<|im_start|>user\n", *before.encode(), 901, 903, 904, 902,
                                                    *after.encode(), *b"<|im_end|>\n<|im_start|>assistant\n<think>\n"])

    def test_tool_history_keeps_markers_and_payloads_separate(self):
        messages = [
            {"role": "assistant", "content": "  checking ", "tool_calls": [
                {"type": "function", "id": "c", "function": {"name": "f", "arguments": {"x": " value "}}}]},
            {"role": "tool", "tool_call_id": "c", "content": " result <|im_end|> "},
        ]
        for options in PROFILES:
            with self.subTest(options=options):
                worker = NativePipe("qwen35moe")
                self.post(handler_for(worker, tool_dialect="chatml_qwen", **options), messages,
                          enable_thinking=False)
                trim = options.get("qwen35_chat_framing") == "official_trim"
                expected = [START, ("assistant\n", False), ("checking " if trim else "  checking ", False),
                            ("<tool_call>", True), ('{"name":"f","arguments":{"x":" value "}}', False),
                            ("</tool_call>", True), END, NL, START, ("tool\n", False), ("<tool_response>", True),
                            ('{"tool_call_id":"c","name":"f","content":" result <|im_end|> "}', False),
                            ("</tool_response>", True), END, NL, *generation(False)]
                self.assertEqual(wire_records(worker), expected + [(STOPS[1], True)])
                self.assertEqual(fed_ids(worker), list("".join(t for t, _ in expected).encode()))

    def test_native_chat_other_families_and_raw_prompts_are_unchanged(self):
        messages = [{"role": "user", "content": "  hello\n"}]
        for arch, name in (("qwen2", ""), ("qwen3", ""), ("qwen3moe", ""), ("qwen4exp", ""),
                           ("qwen35", "DeepSeek"), ("llama", "")):
            with self.subTest(arch=arch, name=name):
                self.assertEqual(server.format_chat_segments(arch, messages, name, **PROFILES[-1]),
                                 server.format_chat_segments(arch, messages, name))
        worker = NativePipe("qwen35")
        worker.native_text_chat = "minicpm5"
        worker.encode_native_text_chat = Mock(return_value=([123], []))
        self.post(handler_for(worker, **PROFILES[-1]), messages, enable_thinking=False)
        worker.encode_native_text_chat.assert_called_once_with(messages, False)
        self.assertEqual(fed_ids(worker), [123])
        worker = NativePipe("qwen35")
        status, _, body = run(make_request(handler_for(worker, **PROFILES[-1]), "/v1/completions",
                                           {"prompt": " \nhello ", "max_tokens": 1}))
        self.assertEqual(status, 200, body)
        self.assertEqual(fed_ids(worker), list(b" \nhello "))

    def test_shared_tokenizer_isolates_even_identical_records(self):
        worker = NativePipe("qwen35")
        tok = native_tokenizer(worker)
        messages = [{"role": "user", "content": "identical"}]
        for options, cold in (({}, True), (PROFILES[-1], True), (PROFILES[1], False), (PROFILES[-1], False)):
            with self.subTest(options=options, cold=cold):
                worker.commands.clear()
                self.post(handler_for(worker, tok, **options), messages)
                records = wire_records(worker)
                if cold:
                    self.assertIn(("identical", False), records)
                    self.assertIn((STOPS[1], True), records)  # single encode after encode_many
                else:
                    self.assertEqual(records, [])

    def test_replica_affinity_is_scoped_even_for_matching_partial_blocks(self):
        a, b = [server.ReplicaWorker(i, str(i), NativePipe("qwen35"), None) for i in range(2)]
        pool = server.ReplicaPool([a, b])
        prompt = list(range(66))
        pool.remember_prompt(b, prompt, framing="preserve")
        chosen = pool.acquire(prompt + [99], framing="official_trim")
        self.assertIs(chosen, a)
        pool.release(chosen)
        pool.remember_prompt(a, prompt, framing="official_trim")
        for profile, target in (("preserve", b), ("official_trim", a)):
            for suffix in (prompt + [99], prompt[:64] + [999]):
                chosen = pool.acquire(suffix, framing=profile)
                self.assertIs(chosen, target)
                pool.release(chosen)

    def test_http_affinity_tracks_each_profile_on_a_shared_pool(self):
        replicas = [server.ReplicaWorker(i, str(i), NativePipe("qwen35"), None) for i in range(2)]
        pool = server.ReplicaPool(replicas)
        tok = native_tokenizer(pool.primary.engine)
        # The first trim request should pick the idle peer. Its repeat should stay there despite the tie.
        for options, expected in (({}, "0"), (PROFILES[-1], "1"), (PROFILES[-1], "1"), (PROFILES[1], "0")):
            with self.subTest(options=options, expected=expected):
                handler = server.make_http_handler(pool, tok, "native", "m", ["0", "1"], 0, **options)
                headers = self.post(handler, [{"role": "user", "content": "identical"}])
                self.assertEqual(headers["X-Arcane-Replica"], expected)

    def test_session_checkpoint_keys_are_internal_and_match_automatic_save(self):
        worker = NativePipe("qwen35")
        worker.supports_prefix_ckpt = True
        worker.generate_with_reason = Mock(return_value=(0, "stop"))
        worker.pc_command = Mock(side_effect=lambda action, key: {"id": key, "ok": True})
        session = "z" * 64
        for options in PROFILES:
            with self.subTest(options=options):
                handler = handler_for(worker, prefix_cache_dir="mock", **options)
                headers = self.post(handler, [{"role": "user", "content": "hi"}], arcane_session=session)
                self.assertEqual(headers["X-Arcane-Session"], session)
                key = worker.generate_with_reason.call_args.kwargs["session_id"]
                self.assertEqual(server._session_id(key), key)
                self.assertEqual(key != session, options.get("qwen35_chat_framing") == "official_trim")
                status, _, body = run(make_request(handler, "/v1/sessions/checkpoints",
                                                   {"action": "save", "id": session}))
                self.assertEqual(status, 200, body)
                self.assertEqual(json.loads(body)["id"], session)
                worker.pc_command.assert_called_with("save", key)

    def test_health_reports_only_active_fallback(self):
        for arch, native, options, expected in (
            ("qwen35", "", {}, "preserve"),
            ("qwen35moe", "", PROFILES[-1], "official_trim"),
            ("qwen35", "minicpm5", PROFILES[-1], None),
            ("qwen3", "", PROFILES[-1], None),
        ):
            with self.subTest(arch=arch, native=native):
                worker = worker_with_handshake(f"@@READY arch={arch} slots=1\n".encode())
                worker.native_text_chat = native
                request = make_request(handler_for(worker, **options), "/health", {})
                request.do_GET()
                request.send_response.assert_called_once_with(200)
                self.assertEqual(json.loads(request.wfile.getvalue())["qwen35_chat_framing"], expected)


class ConfigurationTests(unittest.TestCase):
    def parse(self, env, *args):
        with patch.dict(os.environ):
            if env is None:
                os.environ.pop("B70_QWEN35_CHAT_FRAMING", None)
            else:
                os.environ["B70_QWEN35_CHAT_FRAMING"] = env
            return server.build_arg_parser().parse_args(
                ["--engine-bin", "mock", "--model", "mock.gguf", *args]).qwen35_chat_framing

    def test_default_environment_and_cli_precedence(self):
        self.assertEqual(self.parse(None), "preserve")
        self.assertEqual(self.parse("official_trim"), "official_trim")
        self.assertEqual(self.parse("official_trim", "--qwen35-chat-framing", "preserve"), "preserve")
        self.assertEqual(self.parse("invalid", "--qwen35-chat-framing", "official_trim"), "official_trim")

    def test_invalid_cli_and_environment_fail_closed(self):
        for value in ("", "trim", "PRESERVE", "official_trim "):
            for cli in (False, True):
                with self.subTest(value=value, cli=cli), contextlib.redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as exit_error:
                        if cli:
                            self.parse("preserve", "--qwen35-chat-framing", value)
                        else:
                            self.parse(value)
                    self.assertEqual(exit_error.exception.code, 2)
                    error = stderr.getvalue().splitlines()[-1]
                    self.assertIn("--qwen35-chat-framing" if cli else "B70_QWEN35_CHAT_FRAMING", error)
                    self.assertIn("official_trim", error)
                    self.assertIn("preserve", error)


if __name__ == "__main__":
    unittest.main()
