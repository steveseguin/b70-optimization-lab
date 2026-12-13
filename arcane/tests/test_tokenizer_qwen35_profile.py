#!/usr/bin/env python3
"""CPU-only tests for the explicit Qwen3.5 HF directory Unicode profile."""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import tempfile

INCLUDE = Path(__file__).resolve().parents[1] / "include"
LOADERS = INCLUDE / "loaders"
QWEN35_SHA = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
           r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SOURCE = r"""
#include "tokenizer.hpp"
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    using T = b70::GGUFTokenizer;
    try {
        const std::string_view profile(argv[2]);
        const auto tok = [&] {
            if (profile == "default") return T::from_hf_dir(argv[1]);
            if (profile == "auto") return T::from_gguf(argv[1]);
            if (profile == "tiktoken") return T::from_tiktoken_dir(argv[1]);
            if (profile == "legacy") return T::from_hf_dir(argv[1], T::HfProfile::legacy);
            if (profile == "qwen35") return T::from_hf_dir(argv[1], T::HfProfile::qwen35_unicode_15_1);
            throw std::invalid_argument("unknown test profile");
        }();
        std::string line;
        while (std::getline(std::cin, line)) {
            const bool special = line[0] == '+';
            std::string bytes;
            for (size_t i = 1; i < line.size(); i += 2) {
                bytes += static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16));
            }
            for (auto id : tok.encode(bytes, false, special)) std::cout << id << ' ';
            std::cout << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
"""


def run(binary, model, profile, rows, *, check=True, memo=None):
    wire = "".join(("+" if special else "-") + data.hex() + "\n" for special, data in rows)
    proc = subprocess.run([str(binary), str(model), profile], input=wire,
                          text=True, capture_output=True, timeout=60, check=check,
                          env=None if memo is None else dict(os.environ, ARCANE_TOK_SEGMENT_MEMO=memo))
    if check:
        return [list(map(int, row.split())) for row in proc.stdout.splitlines()]
    return proc


def fixture():
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    vocab = {}
    for b in range(256):
        vocab[chr(b if b in direct else extra)] = b
        extra += b not in direct
    # Merge the UTF-8 bytes of NFC é; decomposed e+acute cannot use this merge.
    vocab[chr(0xC3) + chr(0xA9)] = 256
    added = [{"id": i, "content": text, "special": special, "normalized": False,
              "single_word": False, "lstrip": False, "rstrip": False}
             for i, text, special in ((257, "<marker>", True), (258, "<piece>", False))]
    return {"normalizer": {"type": "NFC"}, "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
    ]}, "added_tokens": added, "model": {"type": "BPE", "vocab": vocab, "merges": [["Ã", "©"]]}}


def local(binary, td):
    def save(data):
        (td / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")

    base = fixture()
    save(base)
    # Two-ID merge hit and miss, then a longer piece that still uses the heap.
    short_pieces = [("é", [256]), ("az", [97, 122]), ("café", [99, 97, 102, 256])]
    for parse_special in (False, True):
        cases = [(parse_special, text.encode()) for text, _ in short_pieces]
        assert run(binary, td, "qwen35", cases) == [ids for _, ids in short_pieces]

    samples = [(flag, "e\u0301<marker>e\u0301<piece>".encode()) for flag in (True, False)]
    assert run(binary, td, "qwen35", samples) == [
        [256, 257, 256, 258], [256, *b"<marker>", 256, 258],
    ]
    legacy_ids = [
        [*b'e\xcc\x81', 257, *b'e\xcc\x81', 258], [*b'e\xcc\x81<marker>e\xcc\x81<piece>'],
    ]
    for profile in ("legacy", "default", "auto"):
        assert run(binary, td, profile, samples) == legacy_ids

    # Even between two valid entries, a non-object must fail strict loading.
    for entry in (None, False, 42, "bad", []):
        bad = copy.deepcopy(base)
        bad["added_tokens"].insert(1, entry)
        save(bad)
        res = run(binary, td, "qwen35", [], check=False)
        assert res.returncode == 1 and "added_tokens" in res.stderr, (entry, res.stderr)
        for profile in ("legacy", "default", "auto"):
            assert run(binary, td, profile, samples) == legacy_ids

    for change in (
        lambda d: d.update(normalizer={"type": "NFKC"}),
        lambda d: d["pre_tokenizer"]["pretokenizers"][0]["pattern"].update(Regex=r"\p{N}+"),
        lambda d: d["pre_tokenizer"]["pretokenizers"][1].update(use_regex=True),
        lambda d: d["added_tokens"][0].update(normalized=True),
        lambda d: d["added_tokens"][0].update(content="é"),
        lambda d: d["model"].update(ignore_merges=True),
    ):
        bad = copy.deepcopy(base)
        change(bad)
        save(bad)
        assert run(binary, td, "qwen35", samples, check=False).returncode == 1
        assert len(run(binary, td, "legacy", samples)) == 2
    save(base)
    for malformed in (b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82"):
        res = run(binary, td, "qwen35", [(False, malformed)], check=False)
        assert res.returncode == 1 and "valid UTF-8" in res.stderr
    print("Local profile, legacy, and refusal cases passed")


def segment_memo(binary, td):
    # More equal-length words than slots guarantees collisions. With the leading
    # space each word fills all 16 byte and ID positions in the fixture.
    words = [b" " + b"a" * 13 + bytes([a, b]) for a in range(97, 113) for b in range(97, 113)]
    diverse = b"".join(words)
    repeated = (" ab café cafe\u0301 東京 😀\n".encode() + words[0] * 2 + b" " + b"b" * 16) * 256
    samples = [diverse[:-1], diverse, diverse + diverse[::-1], diverse * 6 + repeated,
               repeated + b"<marker>" + repeated + b"<piece>" + repeated,
               (b" ab" * 500 + b"<marker>") * 6]
    rows = [(flag, text) for text in samples for flag in (True, False)]
    for profile in ("legacy", "qwen35"):
        expected = run(binary, td, profile, rows, memo="0")
        assert expected[2] == list(diverse)
        assert expected[8] != expected[9]  # parsed vs literal marker
        for mode in ("1", "2"):
            assert run(binary, td, profile, rows, memo=mode) == expected
            bad = [(False, repeated + b"\xe2\x82")]
            if profile == "qwen35":
                res = run(binary, td, profile, bad, check=False, memo=mode)
                assert res.returncode == 1 and "valid UTF-8" in res.stderr
            else:
                assert run(binary, td, profile, bad, memo=mode) == run(binary, td, profile, bad, memo="0")
    print("Segment memo boundaries, collisions, NFC, markers and malformed bytes passed")


def tiktoken_short_pieces(binary, td):
    # Reversed ranks distinguish a lookup from directly returning the raw byte.
    ranks = [base64.b64encode(bytes([b])) + b" " + str(255 - b).encode() for b in range(256)]
    (td / "tiktoken.model").write_bytes(b"\n".join(ranks + [b"YWI= 256", b"YWJj 257"]) + b"\n")
    (td / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": {"258": {"content": "<marker>"}},
    }), encoding="utf-8")
    tests = [(bytes([b]), [255 - b]) for b in range(256)]
    tests += [
        (b"ab", [256]), (b"abc", [257]),
        (b"az", [158, 133]), ("é".encode(), [60, 86]),
    ]
    for allow_special in (False, True):
        rows = [(allow_special, text) for text, _ in tests]
        assert run(binary, td, "tiktoken", rows) == [ids for _, ids in tests]
    rows = [(True, b"ab<marker>az"), (False, b"ab<marker>az")]
    want_literal = [256, *(255 - b for b in b"<marker>az")]
    assert run(binary, td, "tiktoken", rows) == [[256, 258, 158, 133], want_literal]
    print(f"Local tiktoken short-piece cases: {2 * len(tests) + len(rows)}")


def official(binary, model):
    """Optional offline oracle; caller supplies pinned tokenizer.json and tokenizers 0.22.2."""
    import tokenizers
    path = model / "tokenizer.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == QWEN35_SHA
    assert tokenizers.__version__ == "0.22.2"
    tok = tokenizers.Tokenizer.from_file(str(path))
    ranges = [(int(c, 16), int(k, 16)) for c, k in re.findall(
        r"{0x([\dA-F]+), 0x([\dA-F]+)}", (LOADERS / "tokenizer_unicode_classes.hpp").read_text()
    )] + [(0x110000, 0)]
    numbers = list(range(48, 58))
    for (lo, cls), (hi, _) in zip(ranges, ranges[1:]):
        if cls == 0xD1:
            numbers.extend(range(lo, hi))
    samples = [s for cp in numbers for c in [chr(cp)] for s in (' ' + c, 'x' + c + c + 'y', '!?'+c+'。')]
    atoms = ["", "hi ", "Tamil ௧", "cafe\u0301", "foo_2->x;", "😀", "aſ", "'ſ xyz", "👩🏽‍💻",
             "한", "a\u202ff", "std::string", "語言 中文", "in\t", "\n\t\r\na", 'e\u0327\u0301',
             '\u0315\u0300x', 'ｶﾞ', '🙂e\u0301漢', 'good\uFFFDinput']
    rng = random.Random(282)
    samples += ["".join(rng.choices(atoms, k=rng.randrange(1, 16))) for _ in range(512)]
    samples += ["".join(rng.choices("abcdefghijklmnop -_123456789\t\r\n", k=rng.randrange(1, 100)))
                for _ in range(256)]
    for x in json.loads(path.read_text(encoding="utf-8"))["added_tokens"]:
        marker = x["content"]
        samples += [marker, "cafe\u0301" + marker + "தமிழ் ௧", marker + marker, "  " + marker + "  "]
    samples += [atoms[i] * n for i, n in enumerate((32, 64, 128, 256, 512, 1024, 1024, 2048))]
    samples += atoms
    for special in (True, False):
        tok.encode_special_tokens = not special
        rows = [(special, s.encode()) for s in samples]
        expected = [tok.encode(s, add_special_tokens=False).ids for s in samples]
        actual = run(binary, model, "qwen35", rows)
        for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
            if got != want:
                raise AssertionError(f"upstream token ID difference at case {i}, parse_special={special}")
        old = run(binary, model, "legacy", rows)
        assert any(x != y for x, y in zip(old, expected, strict=True)), "legacy difference not exercised"
    print(f"Official Qwen3.5 token ID comparisons: {2 * len(samples)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src, binary = root / "probe.cpp", root / "probe"
        src.write_text(SOURCE, encoding="ascii")
        subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-O2",
                        "-DB70_SHARED_HOST_ONLY", *shlex.split(os.environ.get("CXXFLAGS", "")),
                        "-I", str(LOADERS), "-I", str(INCLUDE / "runtime"),
                        str(src), "-o", str(binary)], check=True, timeout=90)
        local(binary, root)
        segment_memo(binary, root)
        tiktoken_short_pieces(binary, root)
        if args.model:
            official(binary, args.model)


if __name__ == "__main__":
    main()
