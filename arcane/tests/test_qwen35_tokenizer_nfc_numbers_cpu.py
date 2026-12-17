#!/usr/bin/env python3
"""Issue #282. Offline host gates, plus an optional SHA-pinned Qwen3.5 oracle.

Pass --download for the official tokenizer.json only, or --model DIR for a local copy.
Add --require-official when the full reference comparison must run, not skip.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import urllib.request

from test_tokenizer_qwen35_profile import INCLUDE, LOADERS, PATTERN, QWEN35_SHA, fixture

SOURCE = Path(__file__).with_suffix(".cpp")
REV = "e2ef7817335642e36630277239ea21d48f4e9fb4"
PROFILE = "qwen35_unicode_15_1"
FLAGS = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-DB70_SHARED_HOST_ONLY",
         f"-I{INCLUDE}", f"-I{LOADERS}", f"-I{INCLUDE / 'runtime'}"]
MARK = "<|im_end|>"
PIECE = "<tool_call>"
PLAIN = ["", "e\u0301", "é", "한", "한", "ﬁ²Ⅷ", "A\u030a\u0301", "\u0315\u0300x",
         " ௧", " ੧", "x੧੧y", " 1", " ²", " Ⅷ", " 𝟙", " ௧੧", "a\x00b"]


def probe(binary, model, texts, profile, loader="auto", measure=False):
    # E parses special markers. E0 keeps them literal. Ordinary added tokens
    # in the HF profile are matched before normalization in both modes.
    wire = "".join(f"{cmd} {s.encode().hex()}\n" for cmd in ("E", "E0") for s in texts)
    command = [binary, model, loader]
    if measure and Path("/usr/bin/time").is_file():
        command = ["/usr/bin/time", "-f", "peak_rss_KiB=%M", *command]
    proc = subprocess.run(command, input=wire, text=True, capture_output=True, timeout=90)
    if proc.returncode:
        raise AssertionError(proc.stderr)
    identity, *rows = proc.stdout.splitlines()
    assert identity == profile, (loader, identity, profile)
    assert len(rows) == 2 * len(texts)
    if measure:
        print(f"{loader} {len(rows)} requests", proc.stderr.strip().replace("\n", " "))
    ids = []
    for row in rows:
        tag, *values = row.split()
        assert tag == "@@IDS", row
        ids.append(list(map(int, values)))
    return ids


def numbers():
    # Unicode 15.1, including Nd, Nl and No. Do not depend on Python's UCD version.
    ranges = [(int(cp, 16), int(cls, 16)) for cp, cls in re.findall(
        r"{0x([\dA-F]+), 0x([\dA-F]+)}", (LOADERS / "tokenizer_unicode_classes.hpp").read_text()
    )] + [(0x110000, 0)]
    result = list("0123456789")
    for (start, cls), (end, _) in zip(ranges, ranges[1:]):
        if cls == 0xD1:
            result.extend(map(chr, range(start, end)))
    assert len(result) == 1831
    return result


def legacy_controls(binary, root, alphabet):
    # Give both backends a merge that would be lost if Unicode splitting leaked.
    def string(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    def strings(items):
        return struct.pack("<IIQ", 9, 8, len(items)) + b"".join(map(string, items))

    a, b = alphabet[32], alphabet[0xE0]
    fields = {
        "general.architecture": struct.pack("<I", 8) + string("qwen35"),
        "tokenizer.ggml.model": struct.pack("<I", 8) + string("gpt2"),
        "tokenizer.ggml.pre": struct.pack("<I", 8) + string("qwen35"),
        "tokenizer.ggml.tokens": strings(alphabet[:256] + [a + b]),
        "tokenizer.ggml.merges": strings([a + " " + b]),
    }
    gguf = root / "toy.gguf"
    gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) +
                     b"".join(string(k) + v for k, v in fields.items()))
    ranks = [bytes([n]) for n in range(256)] + [b" \xe0"]
    (root / "tiktoken.model").write_bytes(b"".join(
        base64.b64encode(piece) + f" {n}\n".encode() for n, piece in enumerate(ranks)))
    texts = ["e\u0301", "한", " ௧", " ੧"]
    unchanged = [[101, 204, 129], list("한".encode()), [256, 175, 167], [256, 169, 167]] * 2
    assert probe(binary, gguf, texts, "qwen35") == unchanged
    assert probe(binary, root, texts, "qwen4") == unchanged


def synthetic(binary, root, digits):
    path = root / "tokenizer.json"

    def save(data):
        path.write_text(json.dumps(data), encoding="utf-8")

    data = fixture()
    data["version"] = "1.0"
    model = data["model"]
    # Make an illegal space+number merge observable even with a tiny byte vocabulary.
    alphabet = list(model["vocab"])
    for b in sorted({s.encode()[0] for s in digits}):
        pair = [alphabet[32], alphabet[b]]
        model["merges"].append(pair)
        model["vocab"]["".join(pair)] = len(model["vocab"])
    end = len(model["vocab"])
    for i, text in enumerate((MARK, PIECE)):
        data["added_tokens"][i].update(content=text, id=end + i)
    # This unnormalized added token disappears if NFC is run on the whole input.
    raw = "<e\u0301>"
    data["added_tokens"].append(dict(data["added_tokens"][1], content=raw, id=end + 2))
    save(data)
    texts = PLAIN + ["e\u0301" + MARK * 2 + "e\u0301" + PIECE + raw, "e" + MARK + "\u0301"]
    want = [[], [256], [256], list("한".encode()), list("한".encode()), list("ﬁ²Ⅷ".encode()),
            list("Ǻ".encode()), list("\u0300\u0315x".encode()), *[list(s.encode()) for s in PLAIN[8:]]]
    expected = []
    for marker in ([end], list(MARK.encode())):
        expected += want + [[256, *marker, *marker, 256, end + 1, end + 2], [101, *marker, 204, 129]]
    for loader in ("auto", "hf"):
        assert probe(binary, root, texts, PROFILE, loader) == expected
    rows = [" " + n for n in digits]
    assert probe(binary, root, rows, PROFILE) == [list(s.encode()) for s in rows] * 2

    subset = ["e\u0301", " ௧", " ੧", MARK + PIECE]
    legacy = probe(binary, root, subset, "qwen4", "legacy")
    space_e0 = model["vocab"][alphabet[32] + alphabet[0xE0]]
    assert legacy[:4] == [[101, 204, 129], [space_e0, 175, 167], [space_e0, 169, 167], [end, end + 1]]
    assert legacy[-1] == list((MARK + PIECE).encode())

    # Model and added tokens can precede the metadata. Also test direct Split,
    # nested normalizers, unversioned Qwen chat and the versioned non-chat route.
    seq = {"type": "Sequence", "normalizers": [{"type": "NFD"}, {"type": "NFC"}]}
    split = data["pre_tokenizer"]["pretokenizers"][0]
    for updates in ({"normalizer": seq}, {"pre_tokenizer": dict(split, pattern={"Regex": r"\p{N}"})},
                    {"added_tokens": []}):
        save(dict(reversed((data | updates).items())))
        assert probe(binary, root, PLAIN, PROFILE) == want * 2
    save({k: v for k, v in data.items() if k != "version"})
    assert probe(binary, root, texts, PROFILE) == expected

    for normalizer in (None, {"type": "NFKC"}, {"type": "Sequence", "normalizers": [{"type": "NFD"}]},
                       {"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "NFD"}]}):
        save(data | {"normalizer": normalizer})
        assert probe(binary, root, subset, "qwen4") == legacy
    for pre in (None, dict(split, invert=True), dict(split, behavior="Removed"),
                dict(split, pattern={"String": PATTERN}),
                *(dict(split, pattern={"Regex": pattern}) for pattern in
                  (r"\d", r"[^\p{N}]", r"\\p{N}", r"\p{N}+", r"[^|\p{N}|]", r"\|\p{N}|x"))):
        save(data | {"pre_tokenizer": pre})
        assert probe(binary, root, subset, "qwen4") == legacy

    # Exercise directory fallback after a failed JSON load, including profile isolation.
    save(data | {"model": {"type": "BPE", "vocab": {}, "merges": []}})
    legacy_controls(binary, root, alphabet)
    print(f"PASS synthetic E/E0, {len(digits)} numbers, legacy HF, GGUF and tiktoken", flush=True)


def oracle_unavailable(args, reason):
    if args.require_official:
        raise SystemExit(f"ERROR: required official Qwen3.5 oracle unavailable: {reason}")
    print(f"SKIPPED {reason}")


def official(binary, root, digits, args):
    cache = Path(os.getenv("HF_HUB_CACHE", Path(os.getenv("HF_HOME", "~/.cache/huggingface")) / "hub"))
    model = args.model or cache.expanduser() / "models--Qwen--Qwen3.5-0.8B" / "snapshots" / REV
    if not args.model and not (model / "tokenizer.json").is_file():
        if not args.download:
            oracle_unavailable(args, "official oracle (no pinned HF cache, use --download or --model)")
            return
        model = root / "official"
        model.mkdir()
        url = f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{REV}/tokenizer.json"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
        except OSError as e:
            oracle_unavailable(args, f"official oracle (download unavailable: {e})")
            return
        (model / "tokenizer.json").write_bytes(data)
    path = model / "tokenizer.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == QWEN35_SHA
    texts = ["e\u0301", "é", " ௧", " ੧", MARK]
    actual = probe(binary, model, texts, PROFILE)
    assert actual[:5] == [[933], [933], [220, 30464, 100], [220, 63654, 100], [248046]]
    assert actual[5:] == actual[:4] + [[27, 91, 316, 6018, 91, 29]]
    try:
        import tokenizers
    except ImportError:
        oracle_unavailable(args, "extended oracle (python tokenizers unavailable), pinned IDs passed")
        return
    reference = tokenizers.Tokenizer.from_file(str(path))
    texts += PLAIN + [s for n in digits for s in (" " + n, "x" + n + n + "y", "!?" + n + "。")]
    for item in json.loads(path.read_bytes())["added_tokens"]:
        token = item["content"]
        texts += [token, token * 2, "e\u0301" + token + MARK + "한 ੧", "e" + token + "\u0301"]
    actual = probe(binary, model, texts, PROFILE, measure=True)
    for i, cmd in enumerate(("E", "E0")):
        reference.encode_special_tokens = cmd == "E0"
        for j, text in enumerate(texts):
            expected = reference.encode(text, add_special_tokens=False).ids
            got = actual[i * len(texts) + j]
            assert got == expected, (cmd, text, got, expected)
    print(f"PASS official Qwen3.5 {len(actual)} ID lists vs tokenizers {tokenizers.__version__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--require-official", action="store_true",
                        help="fail if the full pinned tokenizer comparison cannot run")
    args = parser.parse_args()
    if args.require_official and not __debug__:
        parser.error("--require-official needs Python assertions enabled; remove -O or PYTHONOPTIMIZE")
    digits = numbers()
    with tempfile.TemporaryDirectory(prefix="qwen35-unicode-") as tmp:
        root = Path(tmp)
        binary = root / "probe"
        for mode, opts in (("optimized", ["-O2"]),
                           ("ASan+UBSan", ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                                           "-fno-omit-frame-pointer", "-no-pie"])):
            subprocess.run(["g++", *FLAGS, *opts, SOURCE, "-o", binary], check=True, timeout=180)
            print(mode, flush=True)
            synthetic(binary, root, digits)
            if mode == "optimized":
                official(binary, root, digits, args)
        icpx = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
        if not Path(icpx).is_file():
            print("SKIPPED bmg-g31 and Xe-LPG syntax (icpx unavailable)")
            return
        for target, flags in (("bmg-g31", ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument",
                                          "-Xs", "-device bmg-g31"]),
                              ("Xe-LPG", ["-fsycl-targets=spir64", "-DB70_XE_LPG=1"])):
            subprocess.run([icpx, *FLAGS, "-fsyntax-only", "-fsycl", *flags, SOURCE], check=True, timeout=120)
            print(f"PASS {target} syntax")


if __name__ == "__main__":
    main()
