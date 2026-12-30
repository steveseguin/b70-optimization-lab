"""CPU checks for the realtime-only, non-thinking Qwen3 generation prompt."""
import unittest
from types import SimpleNamespace

if __package__:
    from . import universal_server as server
else:
    import universal_server as server


# Generation branch shared by the Qwen3-0.6B and Qwen3-4B GGUF templates.
GENERATION = r"""{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}"""
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "<think> <|im_end|>"}]


class RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text, parse_special=True):
        self.calls.append((text, parse_special))
        return list(text.encode())


class RealtimeQwen3Tests(unittest.TestCase):
    def prompt(self, template, arch="qwen3", name="custom"):
        tok = RecordingTokenizer()
        engine = SimpleNamespace(arch=arch, eos_id=2)
        turn = server._RealtimeTurn(SimpleNamespace(engine=engine), (None, engine, tok, name, ["0"],
                                                                   template, None, "none", -1))
        ids, stops, strings, markers, splitter = turn.prompt(MESSAGES)
        return (ids, stops, strings, markers, splitter.in_think), tok.calls

    def test_non_thinking_preserves_the_generated_prefix_for_kp(self):
        ordinary, _ = self.prompt("")
        chat, stops, _ = server.format_chat_segments("qwen3", MESSAGES)
        self.assertEqual(bytes(ordinary[0]), "".join(part for part, _ in chat).encode())
        self.assertTrue(bytes(ordinary[0]).endswith(b"<|im_start|>assistant\n"))
        for template in ("history\n" + GENERATION, GENERATION.replace("\n", "\r\n") + "\r\n"):
            actual, calls = self.prompt(template)
            header = b"<|im_start|>assistant\n"
            empty = b"<think>\n\n</think>\n\n"
            self.assertEqual(bytes(actual[0]), bytes(ordinary[0]).replace(header, header + empty))
            self.assertEqual(bytes(actual[0]).count(empty), 2)
            self.assertEqual(actual[1:], ordinary[1:])
            self.assertFalse(actual[-1])
            self.assertEqual(calls.count(("<think>", True)), 2)
            self.assertEqual(calls.count(("</think>", True)), 2)
            self.assertEqual(calls[-len(stops):], [(stop, True) for stop in stops])
            self.assertIn(("<think> <|im_end|>", False), calls)

    def test_no_guessing_from_labels_history_or_other_architectures(self):
        for template in (None, "history containing <think> and enable_thinking",
                         GENERATION.replace("is false", "is true"), GENERATION.replace("</think>", ""),
                         GENERATION + "\n{{ 'more' }}"):
            with self.subTest(template=template):
                self.assertEqual(self.prompt(template, name="Qwen3-4B"), self.prompt(""))
        for arch in ("qwen2", "qwen3moe", "qwen35", "qwen4exp", "gemma4"):
            with self.subTest(arch=arch):
                self.assertEqual(self.prompt(GENERATION, arch), self.prompt("", arch))


if __name__ == "__main__":
    unittest.main()
