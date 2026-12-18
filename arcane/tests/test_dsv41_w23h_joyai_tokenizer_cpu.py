#!/usr/bin/env python3
"""Wave-23H #525. Offline JoyAI span, byte-BPE and real GGUF checks."""
import os
from pathlib import Path
import random
import re
import string
import struct
import subprocess
import tempfile
import unicodedata

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GGUF = Path("/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/"
            "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf")
PROFILES = ("joyai-llm", "deepseek-v3", "hunyuan-dense", "hy-v4")


def samples():
    log = "ORD-1-0001 | cust=CUST-001 | qty=11 | unit_price=2.50"
    cases = [
        "", log, (log + "\r\n") * 90, "中文1234テスト_abc", "一龥぀ヿ",
        "a\u4dff一龥\u9fa6b\u303f\u3040\u309f\u30a0\u30ff\u3100c", "・あ\u3099カ中",
        "カ・カ", "あ\u3097", "あ\u309b", "\u3040\u309f\u30a0\u30ff", "~/path", " ~", "~é",
        "_price", ".py", "'s", "'re", "--flag", " .py --flag 're", "a.bÉ_x\u0301",
        "a  \r\n  \r \tb\r\n   ", "   123  一  x", "!?\r\n\n  ", "\v\f\t  ",
        "٣９Ⅳ½①𝟛१²", "éΩ한𐐀a\u0301\u20ddकि", "\u0301_é。—€🙂⚡️",
        "©a!ß.Ω$foo", "\u00a0a\u2003\u2028\u2029b\u3000! \u0085",
        "a\x00\x01\x02!b\u200b\u200dΩ\x00\x00", "👩\u200d💻✨_abc",
    ]
    cases += ["123456"[:i] for i in range(1, 7)]
    cases += [p + "abcXYZé" for p in string.punctuation]
    rng = random.Random(0x23)
    alphabet = "abZ._'!$ |  \t\r\n0139Ⅲ½𝟝中あ・Ωéक\u0301\u0903\u20dd—€🙂\u00a0\u2028\u200d"
    cases += ["".join(rng.choices(alphabet, k=rng.randrange(1, 80))) for _ in range(512)]
    return cases


def patterns(texts):
    # Expand Unicode properties over the corpus alphabet for stdlib re.
    alphabet = sorted(set("".join(texts)))

    def prop(categories):
        return re.escape("".join(c for c in alphabet if unicodedata.category(c)[0] in categories))

    return (
        re.compile("[" + prop("N") + "]{1,3}"),
        re.compile(r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"),
        re.compile(rf"[{re.escape(string.punctuation)}][A-Za-z]+|"
                   rf"[^\r\n{prop('LPS')}]?[{prop('LM')}]+|"
                   rf" ?[{prop('PS')}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
    )


def split(text, stages):
    """Apply each stage across both prior matches and gaps, matching llama.cpp bpe_offsets."""
    if not stages:
        if text:
            yield text.encode()
        return
    pos = 0
    for match in stages[0].finditer(text):
        yield from split(text[pos:match.start()], stages[1:])
        yield from split(match[0], stages[1:])
        pos = match.end()
    yield from split(text[pos:], stages[1:])


def vocabulary(texts):
    # Offer merges even across expected split boundaries, including a 4-digit
    # merge. Wrong splits can therefore change public encode() IDs.
    pairs = set()
    for text in texts:
        raw = text.encode()
        pairs.update(zip(raw, raw[1:]))
    merges = [(bytes([a]), bytes([b])) for a, b in sorted(pairs)]
    merges += [(b"00", b"0"), (b"00", b"00"), (b"12", b"3"), (b"12", b"34")]
    tokens = [bytes([i]) for i in range(256)] + [a + b for a, b in merges]
    return tokens, merges


def write_gguf(path, profile, tokens, merges):
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    table = [chr(b if b in direct else next(extra)) for b in range(256)]

    def surface(raw):
        return "".join(table[b] for b in raw)

    def string_field(s):
        data = s.encode()
        return struct.pack("<Q", len(data)) + data

    def array(values):
        return struct.pack("<IIQ", 9, 8, len(values)) + b"".join(map(string_field, values))

    fields = {
        "tokenizer.ggml.model": struct.pack("<I", 8) + string_field("gpt2"),
        "tokenizer.ggml.pre": struct.pack("<I", 8) + string_field(profile),
        "tokenizer.ggml.tokens": array([surface(t) for t in tokens]),
        "tokenizer.ggml.merges": array([surface(a) + " " + surface(b) for a, b in merges]),
    }
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) +
                     b"".join(string_field(k) + v for k, v in fields.items()))


def reference(texts, tokens, merges):
    stages = patterns(texts)
    ranks = {pair: i for i, pair in enumerate(merges)}
    ids = {t: i for i, t in enumerate(tokens)}

    def bpe(piece):
        parts = [bytes([b]) for b in piece]
        while True:
            best = min(((ranks[p], i) for i, p in enumerate(zip(parts, parts[1:])) if p in ranks), default=None)
            if best is None:
                return [ids[p] for p in parts]
            i = best[1]
            parts[i:i + 2] = [parts[i] + parts[i + 1]]

    for text in texts:
        pieces = list(split(text, stages))
        yield [len(p) for p in pieces], [i for p in pieces for i in bpe(p)]


def main():
    texts = samples()
    tokens, merges = vocabulary(texts)
    expected = list(reference(texts, tokens, merges))
    wire = "".join(t.encode().hex() + "\n" for t in texts)
    env = os.environ.copy()
    env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
    with tempfile.TemporaryDirectory(prefix="w23h-joyai-") as tmp:
        exe, toy = Path(tmp) / "probe", Path(tmp) / "toy.gguf"
        for mode, flags in (("-O2", ["-O2"]),
                            ("ASan+UBSan", ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                                            "-fno-omit-frame-pointer", "-no-pie"])):
            subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DB70_SHARED_HOST_ONLY",
                            "-fno-access-control", *include_flags(), *flags, SOURCE, "-o", exe], check=True)
            for profile in PROFILES:
                write_gguf(toy, profile, tokens, merges)
                result = subprocess.run([exe, toy, profile], input=wire, text=True, stdout=subprocess.PIPE,
                                        env=env, check=True)
                for text, row, want in zip(texts, result.stdout.splitlines(), expected, strict=True):
                    got = tuple(list(map(int, field.split())) for field in row.split("|"))
                    if got != want:
                        raise AssertionError((mode, profile, text, got, want))
            print(f"PASS {mode} {len(texts)} texts x {len(PROFILES)} profiles: spans, IDs, decode", flush=True)
            try:
                GGUF.stat()
            except FileNotFoundError:
                print(f"SKIPPED missing {GGUF}", flush=True)
            else:
                subprocess.run([exe, GGUF], env=env, check=True)


if __name__ == "__main__":
    main()
