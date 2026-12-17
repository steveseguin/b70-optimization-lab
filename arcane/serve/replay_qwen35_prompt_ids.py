#!/usr/bin/env python3
"""Opt-in CPU-only Qwen3.5 text-prompt token-ID replay (#497).

Use the pinned Qwen3.5-0.8B tokenizer.json and chat_template.jinja, plus a
CPU arcane_tokenizer built from the source being tested. Requires tokenizers
and Jinja2. Downloads nothing, starts no model and makes no native-template
or tool/media compatibility claim.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

from test_qwen35_framing_profile import (
    LEGACY_REV, PINS, QWEN_REV, SEED, TEMPLATE_SHA256, TOKENIZER_SHA256,
    corpus_1024, digest, legacy_segments, server,
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    got = sha256(data)
    if got != expected:
        raise ValueError(f"{path.name} SHA-256: expected {expected}, got {got}")
    return data


def native_ids(helper, directory, records):
    # Keep the corpus's original segment boundaries; dedup only the lookups.
    unique = list(dict.fromkeys((text, special) for text, special in records if text))
    wire = "".join(f"{'E' if special else 'E0'} {text.encode().hex()}\n" for text, special in unique) + "Q\n"
    proc = subprocess.run([helper, directory], input=wire, text=True, capture_output=True, timeout=120)
    if proc.returncode:
        raise ValueError(f"arcane_tokenizer exited {proc.returncode}: {proc.stderr.strip()}")
    lines = proc.stdout.splitlines()
    if len(lines) != len(unique) + 2 or lines[0] != "@@READY tokenizer" or lines[-1] != "@@BYE":
        raise ValueError(f"invalid tokenizer handshake or reply count (expected {len(unique)} ID replies)")
    out = {("", special): [] for special in (True, False)}
    for i, (key, reply) in enumerate(zip(unique, lines[1:-1])):
        fields = reply.split()
        if not fields or fields[0] != "@@IDS" or any(not s.isascii() or not s.isdecimal() for s in fields[1:]):
            raise ValueError(f"invalid ID reply at record {i}: {reply!r}")
        out[key] = [int(n) for n in fields[1:]]
    return out


def locate_token(records, length, pos):
    for index, record in enumerate(records):
        size = length(record)
        if pos < size:
            return {"record": index, "mode": "E" if record[1] else "E0", "record_token_index": pos}
        pos -= size
    return None


def replay(helper, directory, reference, template, markers, cases):
    staged = []
    for index, (arch, messages, options, thinking) in enumerate(cases):
        trimmed = [dict(m, content=m["content"].strip()) for m in messages]
        official = template.render(messages=messages, enable_thinking=thinking, add_generation_prompt=True)
        enabled = server._resolve_thinking(arch, options, "")
        for profile, turns in (("preserve", messages), ("official_trim", trimmed)):
            expected = legacy_segments(arch, turns, thinking)[0]
            if profile == "official_trim" and "".join(text for text, _ in expected) != official:
                raise ValueError(f"reference segmentation does not reproduce pinned Jinja text at case {index}")
            kwargs = {} if profile == "preserve" else {"qwen35_chat_framing": profile}
            actual = server.format_chat_segments(arch, messages, enable_thinking=enabled, **kwargs)[0]
            staged.append((index, profile, actual, expected, official,
                           any(mark in m["content"] for mark in markers for m in messages)))
    encoded = native_ids(helper, directory, (r for _, _, actual, _, _, _ in staged for r in actual))

    @lru_cache(maxsize=None)
    def hf(text, special):
        if not text:
            return []
        reference.encode_special_tokens = not special
        return reference.encode(text, add_special_tokens=False).ids

    vector_lists = {profile: {"actual": [], "reference": []} for profile in ("preserve", "official_trim")}
    mismatches = {name: 0 for name in vector_lists}
    first = None
    flat_counts = {kind: {"total": 0, "same_ids": 0} for kind in ("plain", "literal_special_marker")}
    for index, profile, actual, expected, official, literal in staged:
        got = [tok for record in actual for tok in encoded[record]]
        want = [tok for text, special in expected for tok in hf(text, special)]
        vector_lists[profile]["actual"].append(got)
        vector_lists[profile]["reference"].append(want)
        if got != want:
            mismatches[profile] += 1
            if first is None:
                pos = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                first = {"case": index, "profile": profile, "token_index": pos,
                         "arcane_ids": got[pos:pos + 8], "reference_ids": want[pos:pos + 8],
                         "arcane_record": locate_token(actual, lambda record: len(encoded[record]), pos),
                         "reference_record": locate_token(expected, lambda record: len(hf(*record)), pos)}
        if profile == "official_trim":
            bucket = flat_counts["literal_special_marker" if literal else "plain"]
            bucket["total"] += 1
            bucket["same_ids"] += want == hf(official, True)
    return {
        "cases_per_profile": len(cases),
        "mismatches": mismatches,
        "first_mismatch": first,
        "ordered_vector_sha256": {p: {k: digest(v) for k, v in lists.items()} for p, lists in vector_lists.items()},
        "flat_official_hf_ids_diagnostic": flat_counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="directory containing the two pinned files")
    parser.add_argument("--helper", type=Path, required=True, help="CPU arcane_tokenizer executable")
    args = parser.parse_args()
    try:
        tokenizer_bytes = pinned(args.model / "tokenizer.json", TOKENIZER_SHA256)
        template_bytes = pinned(args.model / "chat_template.jinja", TEMPLATE_SHA256)
        helper = args.helper.resolve(strict=True)
        helper_hash = sha256(helper.read_bytes())
        cases = list(corpus_1024())
        corpus_hash = digest(cases)
        if len(cases) != 1024 or corpus_hash != PINS["corpus_sha256"]:
            raise ValueError("seeded prompt corpus does not match Wave-22O")
        import jinja2
        import tokenizers

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        template = env.from_string(template_bytes.decode())
        meta = json.loads(tokenizer_bytes)
        markers = tuple(t["content"] for t in meta["added_tokens"] if t["special"] and t["content"])
        with tempfile.TemporaryDirectory(prefix="arcane-qwen35-prompt-ids-") as temp:
            directory = Path(temp)
            # Neither reference nor Arcane may read an unpinned neighboring tokenizer configuration.
            path = directory / "tokenizer.json"
            path.write_bytes(tokenizer_bytes)
            reference = tokenizers.Tokenizer.from_file(str(path))
            report = replay(helper, directory, reference, template, markers, cases)
        if sha256(helper.read_bytes()) != helper_hash:
            raise ValueError("CPU helper changed during replay")
        print(json.dumps(report | {
            "scope": "Qwen3.5 Python text fallback; Arcane auto tokenizer profile on exact tokenizer.json only",
            "seed": SEED, "corpus_sha256": corpus_hash, "legacy_formatter_revision": LEGACY_REV,
            "reference_artifact": QWEN_REV, "tokenizer_sha256": TOKENIZER_SHA256,
            "template_sha256": TEMPLATE_SHA256, "helper_sha256": helper_hash,
            "python_version": platform.python_version(), "jinja2_version": jinja2.__version__,
            "tokenizers_version": tokenizers.__version__,
        }, indent=2))
        return 1 if report["first_mismatch"] is not None else 0
    except (OSError, ValueError, ImportError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Qwen3.5 prompt ID replay: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
