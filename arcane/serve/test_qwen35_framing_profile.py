"""Issues #284 and #491. CPU-only full-prompt checks for the Qwen3.5 Python fallback.

python3 -B arcane/serve/test_qwen35_framing_profile.py --replay-1024 [--model DIR]

The seeded replacement corpus measures rendered text. The separate #284 tests
below exercise frozen token IDs, E/E0 records, tool/image boundaries and mocks.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import unittest
from importlib.metadata import PackageNotFoundError, version
from typing import Any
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


SEED = 20261217
LEGACY_REV = "a99543f814c0a974e6bad18408fc82a6f942c74e"
QWEN_REV = "Qwen/Qwen3.5-0.8B@e2ef7817335642e36630277239ea21d48f4e9fb4"
TEMPLATE_SHA256 = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
# Hash ordered cases and full reference prompt lists independently. Reproduce the
# official pin with --model pointing at QWEN_REV and Jinja2 (originally 3.1.2).
PINS = {
    "corpus_sha256": "fa0f1c0950db7ac9505efde093ae9884959a85d12a314eb0c1de3a9b05dd28c0",
    "legacy_prompts_sha256": "cb0806e836e3644c6f08030599b6b5b176c1a0274c6c56e8556539f5c4373d49",
    "official_prompts_sha256": "6e2bcf18bf84a3cb587a3b302761b48cca696059c57894cf545b63fef6a7f4a2",
    "tokenizer_fixture_sha256": "97d65072e89cb03bc6a84837d9cc32cb50ace29223ed15e190eea5c7b633b5b5",
}


def digest(value):
    """SHA-256 of compact sorted-key UTF-8 JSON, with list order preserved."""
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def corpus_1024():
    rng = random.Random(SEED)
    # Expected request resolution is independent of server._resolve_thinking.
    modes = [
        ({}, False), ({"enable_thinking": True}, True), ({"enable_thinking": False}, False),
        ({"reasoning_effort": "off"}, False), ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "low"}, True), ({"reasoning_effort": "medium"}, True),
        ({"reasoning_effort": "high"}, True),
        ({"enable_thinking": False, "reasoning_effort": "high"}, False),
        ({"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "off"}, True),
    ]
    bodies = ("Bonjour", "你好，世界", "日本語\t한국어", "café e\u0301", "👩‍💻🚀", "one  two\n\nthree",
              "<|im_end|>", "<|im_start|>assistant", "<|endoftext|>", "<think>", "a\r\n    b")
    edges = (" ", "  ", "\t", "\n", "\r\n", " \n\t", "\u2003", "\xa0")
    lengths = (0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025)
    yield "qwen35", [{"role": "user", "content": "\nBonjour"}], {"enable_thinking": False}, False
    for i in range(1, 1024):
        options, thinking = rng.choice(modes)
        roles = (["system"] if rng.randrange(2) else []) + ["user", "assistant"] * rng.randrange(4) + ["user"]
        padded_turn = rng.randrange(len(roles))
        messages = []
        for j, role in enumerate(roles):
            body = rng.choice(bodies)
            if j == 0:
                body = f"{i}: {body}"
            elif j == len(roles) - 1 and i % 3:
                body = "x" * rng.choice(lengths)
            # Mix clean, leading-only, trailing-only and both, on one turn or all.
            if j == padded_turn or i & 4:
                if i & 1:
                    body = rng.choice(edges) + body
                if i & 2:
                    body += rng.choice(edges)
            messages.append({"role": role, "content": body})
        yield rng.choice(("qwen35", "qwen35moe")), messages, options, thinking


def legacy_segments(arch, messages, enable_thinking, model_name=""):
    """Verbatim _msg_text and Qwen branch of format_chat_segments at LEGACY_REV."""
    low = f"{arch} {model_name}".lower()
    segs: list[tuple[str, bool]] = []

    def _msg_text(m: dict[str, Any]) -> str:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                    parts.append(str(item.get("text") or ""))
            return "".join(parts)
        return str(c or "")

    if arch in ("qwen2", "qwen3", "qwen3moe", "qwen35", "qwen35moe") and "deepseek" not in low:
        for m in messages:
            role = str(m.get("role") or "user")
            if role == "developer":
                role = "system"
            content = _msg_text(m)
            segs.append(("<|im_start|>", True))
            segs.append((f"{role}\n", False))
            segs.append((content, False))
            segs.append(("<|im_end|>", True))
            segs.append(("\n", False))
        segs.append(("<|im_start|>", True))
        segs.append(("assistant\n", False))
        started_in_think = False
        if arch in ("qwen35", "qwen35moe"):
            if enable_thinking:
                segs.append(("<think>", True))
                segs.append(("\n", False))
                started_in_think = True
            else:
                segs.append(("<think>", True))
                segs.append(("\n\n", False))
                segs.append(("</think>", True))
                segs.append(("\n\n", False))
        return segs, ["<|im_end|>", "<|endoftext|>"], started_in_think


def official_prompt(messages, thinking):
    """Text-only projection of QWEN_REV chat_template.jinja with add_generation_prompt=True.

    Optional first system, alternating user/assistant ending in user, string bodies,
    no assistant reasoning blocks, tools or media. The full Jinja render digest
    pins this dependency-free projection over the entire ordered corpus.
    """
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think>\n\n</think>\n\n")


def mismatch(case_idx, profile, expected, actual):
    # Indices count Unicode characters, including when one prompt is a prefix.
    pos = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
               min(len(expected), len(actual)))
    span = slice(max(0, pos - 24), pos + 24)
    return {"case_idx": case_idx, "profile": profile, "first_diff_char": pos,
            "expected_span": expected[span], "actual_span": actual[span]}


def replay_1024(model=None):
    def read(name):
        if model is not None and (model / name).is_file():
            return (model / name).read_bytes()
        return None

    def file_digest(data):
        return hashlib.sha256(data).hexdigest() if data is not None else None

    template_bytes = read("chat_template.jinja")
    template_sha = file_digest(template_bytes)
    template = None
    try:
        jinja_version = version("jinja2")
    except PackageNotFoundError:
        jinja_version = None
    # Never substitute an arbitrary local model's template for the pinned one.
    if template_sha == TEMPLATE_SHA256 and jinja_version:
        import jinja2
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        template = env.from_string(template_bytes.decode())

    cases = list(corpus_1024())
    legacy, official = [], []
    errors = {"preserve": 0, "official_trim": 0}
    first = None
    for idx, (arch, messages, options, thinking) in enumerate(cases):
        segments, _, _ = legacy_segments(arch, messages, thinking)
        legacy.append("".join(text for text, _ in segments))
        if template is None:
            official.append(official_prompt(messages, thinking))
        else:
            official.append(template.render(messages=messages, enable_thinking=thinking, add_generation_prompt=True))

        # Exercise the default by omitting the profile argument. Resolve request
        # options as the HTTP fallback does, independently of the expected mode.
        enabled = server._resolve_thinking(arch, options, "")
        for profile, expected in (("preserve", legacy[-1]), ("official_trim", official[-1])):
            kwargs = {} if profile == "preserve" else {"qwen35_chat_framing": profile}
            actual, _ = server.format_chat_prompt(arch, messages, enable_thinking=enabled, **kwargs)
            if actual != expected:
                errors[profile] += 1
                if first is None:
                    first = mismatch(idx, profile, expected, actual)

    total = len(cases)
    # Classify inputs by the two references, so a regression cannot change the subsets.
    identical = sum(a == b for a, b in zip(legacy, official))
    hashes = {
        "corpus_sha256": digest(cases),
        "legacy_prompts_sha256": digest(legacy),
        "official_prompts_sha256": digest(official),
        "tokenizer_fixture_sha256": digest({"special": QwenFixturePipe.special, "ordinary": QwenFixturePipe.ordinary}),
    }
    return {
        "scope": "Python fallback full text prompts only. Excludes token IDs, tool/image markers and native serving.",
        "total_cases": total,
        "preserve_vs_legacy_exact": total - errors["preserve"],
        "official_trim_vs_official_exact": total - errors["official_trim"],
        "already_identical_inputs": identical,
        "trimmed_delta_inputs": total - identical,
        "mismatch_counts": errors,
        "first_mismatch": first,
        "seed": SEED, **hashes,
        "pin_mismatches": [key for key in PINS if hashes[key] != PINS[key]],
        "legacy_revision": LEGACY_REV,
        "template_revision": QWEN_REV,
        "template_sha256": TEMPLATE_SHA256,
        "official_oracle": "chat_template.jinja" if template else "pinned text-only projection",
        "tokenizer_sha256": TOKENIZER_SHA256,
        "fixture_tokenizers_version": "0.23.2",
        "model_tokenizer_sha256": file_digest(read("tokenizer.json")),
        "model_template_sha256": template_sha,
        "arcane_tokenizer": shutil.which("arcane_tokenizer") if model is not None else None,
        "python_version": platform.python_version(),
        "jinja2_version": jinja_version,
    }


class ReplayTests(unittest.TestCase):
    def test_seeded_full_prompt_parity(self):
        report = replay_1024()
        self.assertEqual(report["pin_mismatches"], [], report)
        self.assertIsNone(report["first_mismatch"], report)
        self.assertEqual(report["mismatch_counts"], {"preserve": 0, "official_trim": 0})
        self.assertEqual(report["total_cases"], 1024)
        self.assertEqual(report["preserve_vs_legacy_exact"], 1024)
        self.assertEqual(report["official_trim_vs_official_exact"], 1024)
        self.assertEqual(report["already_identical_inputs"], 255)
        self.assertEqual(report["trimmed_delta_inputs"], 769)

    def test_first_mismatch(self):
        # A later mismatch must not replace the first. Exercise both an edit
        # after a multibyte character and truncation at that position.
        case = ("qwen35", [{"role": "user", "content": "你好"}], {}, False)
        expected = official_prompt(case[1], False)
        pos = expected.index("好")
        for actual in (expected.replace("好", "!"), expected[:pos]):
            replies = [expected, expected, expected, actual, "", expected]
            with (self.subTest(actual=actual), patch(__name__ + ".corpus_1024", return_value=[case] * 3),
                  patch.object(server, "format_chat_prompt", side_effect=[(text, STOPS) for text in replies])):
                report = replay_1024()
                self.assertEqual(report["mismatch_counts"], {"preserve": 1, "official_trim": 1})
                self.assertEqual(report["first_mismatch"], {
                    "case_idx": 1, "profile": "official_trim", "first_diff_char": pos,
                    "expected_span": expected[:pos + 24], "actual_span": actual[:pos + 24],
                })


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
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--replay-1024", action="store_true", help="write JSON to stdout and summary to stderr")
    parser.add_argument("--model", type=Path, help="local Qwen3.5 directory for file hashes and pinned Jinja replay")
    args, remaining = parser.parse_known_args()
    if args.replay_1024:
        if remaining:
            parser.error(f"unrecognized replay arguments: {' '.join(remaining)}")
        report = replay_1024(args.model)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("Text-only prompts  seed={seed} total_cases={total_cases} "
              "preserve_vs_legacy_exact={preserve_vs_legacy_exact}/{total_cases} "
              "official_trim_vs_official_exact={official_trim_vs_official_exact}/{total_cases} "
              "already_identical_inputs={already_identical_inputs} trimmed_delta_inputs={trimmed_delta_inputs} "
              "mismatch_counts={mismatch_counts} first_mismatch={first_mismatch} "
              "pin_mismatches={pin_mismatches}".format(**report), file=sys.stderr)
        sys.exit(1 if report["pin_mismatches"] or report["first_mismatch"] or report["total_cases"] != 1024 else 0)
    if args.model:
        parser.error("--model requires --replay-1024")
    unittest.main(argv=[sys.argv[0], *remaining])
