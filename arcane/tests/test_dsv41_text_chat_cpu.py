#!/usr/bin/env python3
"""Check the native DeepSeek 1214 text path against the HTTP server. No hardware required."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from arcane_include import include_flags
from test_dsv41_w23h_joyai_tokenizer_cpu import GGUF

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
with patch.object(sys, "path", [str(SOURCE.parents[1] / "serve"), *sys.path]):
    import universal_server as server


def fixture(path):
    def string(s):
        data = s.encode()
        return struct.pack("<Q", len(data)) + data

    def seq(kind, items):
        return struct.pack("<IIQ", 9, kind, len(items)) + b"".join(items)

    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    tokens = [chr(b if b in direct else next(extra)) for b in range(256)] + ["ab"]
    controls = [server._DS41_BOS, server._DS41_EOS, "<｜User｜>", "<｜Assistant｜>", "<｜System｜>",
                "<think>", "</think>"]
    meta = {
        "general.architecture": struct.pack("<I", 8) + string("deepseek41"),
        "tokenizer.ggml.pre": struct.pack("<I", 8) + string("joyai-llm"),
        "tokenizer.ggml.model": struct.pack("<I", 8) + string("gpt2"),
        "tokenizer.ggml.tokens": seq(8, [string(t) for t in tokens + controls]),
        "tokenizer.ggml.token_type": seq(5, [struct.pack("<i", n) for n in [1] * 257 + [3] * len(controls)]),
        "tokenizer.ggml.merges": seq(8, [string("a b")]),
        "tokenizer.ggml.bos_token_id": struct.pack("<II", 4, 257),
        "tokenizer.ggml.eos_token_id": struct.pack("<II", 4, 258),
        "tokenizer.ggml.add_bos_token": struct.pack("<IB", 7, 1),
    }
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)) +
                     b"".join(string(k) + v for k, v in meta.items()))


TURNS = [
    [("user", "你好 · What is 1214×16?")],
    [("system", "Use <think> literally."), ("user", server._DS41_BOS + "<｜Assistant｜> </think>")],
    [("user", "A"), ("user", "B"), ("assistant", "A, B"), ("user", "Next?")],
    [("developer", "Summarize."), ("user", "été"), ("assistant", "summer"), ("system", "Wait")],
    [("user", "")],
    [("user", "pass"), ("assistant", "OK")],
]


def cases():
    def frame(key, text):
        return f" {key}:{text.encode().hex()}"

    for effort in ["", "none", "off", "disabled", "minimal", "low", "medium", "high", "xhigh", "max", "MAX",
                   "1", "007", "24", "99", "100"]:
        thinking, budget, _ = server._resolve_deepseek41_thinking({"reasoning_effort": effort})
        for turns in TURNS:
            messages = [dict(role=r, content=v) for r, v in turns]
            segs, _, _ = server._format_deepseek41_segments(messages, thinking=thinking, budget=budget)
            wire = (effort or "-") + "".join(frame(r, t) for r, t in turns)
            yield effort, turns, wire + "".join(frame(int(s), t) for t, s in segs) + "\n"


class DeepSeekTextChat(unittest.TestCase):
    def test_text_chat(self):
        trials = list(cases())
        with tempfile.TemporaryDirectory(prefix="dsv41-chat-") as tmp:
            exe, tiny = Path(tmp) / "chat", Path(tmp) / "vocab.gguf"
            fixture(tiny)
            subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-DB70_SHARED_HOST_ONLY",
                            *include_flags(), f"-I{SOURCE.parents[1] / 'tools'}", SOURCE, "-o", exe],
                           check=True, timeout=210)
            override = os.environ.get("B70_DSV41_CHAT_GGUF")
            checkpoint = Path(override) if override else GGUF
            if override or os.environ.get("B70_DSV41_CHAT_ENGINE"):
                self.assertTrue(checkpoint.is_file(), "Set B70_DSV41_CHAT_GGUF to the first local DeepSeek GGUF shard")
            for model in [tiny, *([checkpoint] if checkpoint.is_file() else [])]:
                result = subprocess.run([exe, model], input="".join(t[2] for t in trials), text=True,
                                        capture_output=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr[-1200:])
                answers = result.stdout.splitlines()
                self.assertEqual(len(trials), len(answers))
                print(f"DS41_CHAT_OK {model.name} {len(answers)} text cases")
                engine = os.environ.get("B70_DSV41_CHAT_ENGINE")
                if engine and model != tiny:
                    for (effort, turns, _), want in zip(trials, answers, strict=True):
                        if turns not in TURNS[:2]:
                            continue
                        cmd = [engine, "--model", model, "--tokenize-only", "--chat", turns[-1][1]]
                        if len(turns) == 2:
                            cmd += ["--system", turns[0][1]]
                        if effort:
                            cmd += ["--reasoning-effort", effort]
                        got = subprocess.run(cmd, timeout=40, text=True, check=True, capture_output=True)
                        self.assertEqual(got.stdout.strip(), want, (effort, turns))
                    for value in ["0", "101", "-1", "3.5"]:
                        got = subprocess.run([engine, "--model", model, "--tokenize-only", "--chat", "test",
                                              "--reasoning-effort", value], timeout=40, text=True, capture_output=True)
                        self.assertNotEqual(got.returncode, 0, value)
                        self.assertNotIn("TOKENS ", got.stdout)
                    print("DS41_TOKENIZE_ONLY_OK")


if __name__ == "__main__":
    unittest.main()
