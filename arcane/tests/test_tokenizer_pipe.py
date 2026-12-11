#!/usr/bin/env python3
"""CPU-only checks for the native tokenizer helper's V/E/E0 pipe."""
from pathlib import Path
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ARCANE = HERE.parent


def compile_command(cxx, out):
    """Same host-only g++ line build.sh uses for arcane_tokenizer (no SYCL, no GPU)."""
    inc = ARCANE / "include"
    return [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-DB70_SHARED_HOST_ONLY",
            f"-I{inc}", f"-I{inc / 'runtime'}", f"-I{inc / 'loaders'}",
            str(ARCANE / "tools" / "arcane_tokenizer.cpp"), "-o", str(out)]


def tiny_gguf(path):
    """A byte-complete GPT-2 alphabet, one merge and one control token; no weights."""
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    tokens = []
    next_extra = 256
    for b in range(256):
        tokens.append(chr(b if b in direct else next_extra))
        next_extra += b not in direct
    tokens += ["ab", "<|control|>"]

    def txt(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def seq(t, values):
        return struct.pack("<IIQ", 9, t, len(values)) + b"".join(values)

    items = {
        "general.architecture": struct.pack("<I", 8) + txt("qwen4exp"),
        "tokenizer.ggml.model": struct.pack("<I", 8) + txt("gpt2"),
        "tokenizer.ggml.pre": struct.pack("<I", 8) + txt("qwen2"),
        "tokenizer.ggml.tokens": seq(8, [txt(t) for t in tokens]),
        "tokenizer.ggml.merges": seq(8, [txt("a b")]),
        "tokenizer.ggml.token_type": seq(5, [struct.pack("<i", t) for t in [1] * 257 + [3]]),
    }
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) +
                     b"".join(txt(k) + v for k, v in items.items()))


class NativeTokenizerPipeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = os.environ.get("CXX", "c++")
        if not shutil.which(cxx):
            raise unittest.SkipTest("no host C++ compiler")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.model = Path(tmp.name) / "toy.gguf"
        cls.tool = Path(tmp.name) / "arcane-tokenizer"
        tiny_gguf(cls.model)
        subprocess.run(compile_command(cxx, cls.tool), check=True, timeout=120)

    def wire(self, *lines):
        proc = subprocess.run([str(self.tool), str(self.model)], input="\n".join(lines) + "\n",
                              text=True, check=True, capture_output=True, timeout=15)
        replies = proc.stdout.splitlines()
        self.assertEqual(replies[0], "@@READY tokenizer")
        return replies[1:]

    @staticmethod
    def command(text, special=True):
        return ("E " if special else "E0 ") + text.encode("utf-8").hex()

    def test_vocabulary_and_stop(self):
        lines = self.wire("V", "Q", "V")
        self.assertEqual(lines[0], "@@VOCAB 258")
        self.assertEqual([bytes.fromhex(x) for x in lines[1:257]], [bytes([i]) for i in range(256)])
        self.assertEqual(bytes.fromhex(lines[257]), b"ab")
        self.assertEqual(lines[-1], "@@BYE")

    def test_merges_and_special_segment_boundaries(self):
        text = "ab<|control|>ab"
        rows = self.wire(self.command(text), self.command(text, False),
                         self.command("a"), self.command("b"), "E", "E0")
        self.assertEqual(rows, ["@@IDS 256 257 256", "@@IDS 256 " +
                                " ".join(str(b) for b in b"<|control|>") + " 256",
                                "@@IDS 97", "@@IDS 98", "@@IDS", "@@IDS"])

    def test_multilingual_bytes_and_prompt_order(self):
        texts = ["café", "中文", "ελληνικά", "🙂", "أهلا", "किताब", "tool:\n{\"q\":\"東京\"}"]
        rows = self.wire(*(self.command(t, i % 2 == 0) for i, t in enumerate(texts)))
        self.assertEqual(rows, ["@@IDS " + " ".join(str(b) for b in t.encode("utf-8")) for t in texts])

    def test_idle_worker_does_not_accept_decode(self):
        self.assertEqual(self.wire("R", "G 1", self.command("ab"), "Q"),
                         ["@@ERR unknown_tokenizer_command", "@@ERR unknown_tokenizer_command", "@@IDS 256", "@@BYE"])


if __name__ == "__main__":
    unittest.main()
