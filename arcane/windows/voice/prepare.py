"""Stage pinned publisher files for the Arcane Voice CPU tests. No framework required."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickletools
import struct
import tempfile
import urllib.request
import zipfile

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "build" / "voice-data"
KOKORO = "https://huggingface.co/hexgrad/Kokoro-82M/resolve/f3ff3571791e39611d31c381e3a41a3af07b4987/"
WHISPER = "https://huggingface.co/openai/whisper-tiny.en/resolve/87c7102498dcde7456f24cfd30239ca606ed9063/"
CMUDICT = "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/"
# Silero release v6.3. The historical directory name is part of the CLI contract.
SILERO = "https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/"

# Destination -> (publisher URL, byte length, SHA-256).
SOURCES = {
    "cmudict/cmudict.dict": (
        CMUDICT + "cmudict.dict",
        3618488,
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
    ),
    "cmudict/LICENSE": (
        CMUDICT + "LICENSE",
        1754,
        "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a",
    ),
    "kokoro-82m/config.json": (
        KOKORO + "config.json",
        2351,
        "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
    ),
    "kokoro-82m/kokoro-v1_0.pth": (
        KOKORO + "kokoro-v1_0.pth",
        327212226,
        "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4",
    ),
    "kokoro-82m/voices/af_bella.pt": (
        KOKORO + "voices/af_bella.pt",
        523425,
        "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6",
    ),
    "kokoro-82m/voices/af_heart.pt": (
        KOKORO + "voices/af_heart.pt",
        523425,
        "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff",
    ),
    "kokoro-82m/voices/am_adam.pt": (
        KOKORO + "voices/am_adam.pt",
        523420,
        "ced7e284aba12472891be1da3ab34db84cc05cc02b5889535796dbf2d8b0cb34",
    ),
    "silero-vad-v5/LICENSE": (
        SILERO + "LICENSE",
        1075,
        "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b",
    ),
    "silero-vad-v5/silero_vad_16k.safetensors": (
        SILERO + "src/silero_vad/data/silero_vad_16k.safetensors",
        1239740,
        "64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d",
    ),
    "whisper-tiny-en/added_tokens.json": (
        WHISPER + "added_tokens.json",
        34604,
        "560be47bea388757f8d4cc185c5d82067426cbb6361e38016dd90ddc01ab203a",
    ),
    "whisper-tiny-en/config.json": (
        WHISPER + "config.json",
        1937,
        "b5366317df280f79e6cc366f259f379674f81a8721d458acf2e00680ccb10b1d",
    ),
    "whisper-tiny-en/generation_config.json": (
        WHISPER + "generation_config.json",
        1621,
        "38744c19d5cede6ff4dab5079c6d6ddc02ca726960bbef208fb602ad5a030eab",
    ),
    "whisper-tiny-en/model.safetensors": (
        WHISPER + "model.safetensors",
        151060136,
        "db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad",
    ),
    "whisper-tiny-en/preprocessor_config.json": (
        WHISPER + "preprocessor_config.json",
        184990,
        "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
    ),
    "whisper-tiny-en/special_tokens_map.json": (
        WHISPER + "special_tokens_map.json",
        1830,
        "014f8f802366ed818919550be0ad9e35907327cb9e142e8aaa102420f460bda8",
    ),
    "whisper-tiny-en/tokenizer_config.json": (
        WHISPER + "tokenizer_config.json",
        805,
        "14f84bdf4b9ecdbd4738ddc81c17a1baedfc02bb93c6e049c951e15a1b40b70d",
    ),
    "whisper-tiny-en/vocab.json": (
        WHISPER + "vocab.json",
        798156,
        "3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7",
    ),
}

# The SafeTensors layout below uses sorted keys and an eight-byte aligned header.
OUTPUTS = {
    "kokoro-82m/kokoro-v1_0.safetensors": (
        327118984,
        "c7ee8bb277c1468eb4e1b62de4449678416833a0c0a890e9e68d694602af0fd3",
    ),
    "kokoro-82m/voices/af_bella.safetensors": (
        522320,
        "112d310468cbb3cf23404d3d0b50ad3adf017b87bf38bf9edd15f4ad572df6a3",
    ),
    "kokoro-82m/voices/af_heart.safetensors": (
        522320,
        "2c1c733b0e6576c810e268d3e440c21dea4e0f0131a3ba4cfc98d7fe6136d094",
    ),
    "kokoro-82m/voices/am_adam.safetensors": (
        522320,
        "a4f60a3b9c20353c2604a17485ba53260502a758681a84d41e8af53cc559d929",
    ),
}


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def verify(path, size, sha256):
    check(not path.is_symlink() and path.is_file(), f"Expected a regular file at {path}")
    check(path.stat().st_size == size, f"Unexpected size for {path}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    check(digest.hexdigest() == sha256, f"SHA-256 mismatch for {path}")


def stage(path, write, size, sha256):
    """Validate a sibling temporary file before installing it without replacing existing data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            write(out)
        verify(tmp, size, sha256)
        if os.name == "nt":
            tmp.rename(path)  # Windows rename refuses an existing destination.
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def download(out, url, size):
    with urllib.request.urlopen(url, timeout=90) as src:
        check(src.geturl().startswith("https://"), "Expected HTTPS")
        remaining = size
        while remaining:
            chunk = src.read(min(1024 * 1024, remaining))
            check(chunk, f"Short download for {url}")
            out.write(chunk)
            remaining -= len(chunk)
        check(not src.read(1), f"Oversized download for {url}")


def metadata(src):
    """Read the pinned PyTorch ZIP metadata as data. Never unpickle or resolve a class.

    GLOBAL only pushes an inert name. REDUCE recognizes two layouts and creates
    a plain dictionary or a tuple of storage coordinates. BUILD drops auxiliary
    metadata. Reject any opcodes outside the pinned F32 checkpoints.
    """
    stack = []
    marks = []
    memo = {}

    def group():
        cut = marks.pop()
        args = stack[cut:]
        del stack[cut:]
        return tuple(args)

    for op, a, _ in pickletools.genops(src):
        n = op.name
        if n == "PROTO":
            check(a == 2, "protocol")
        elif n == "MARK":
            marks.append(len(stack))
        elif n in ["BININT", "BININT1", "BININT2", "BINUNICODE"]:
            stack.append(a)
        elif n == "NEWFALSE":
            stack.append(False)
        elif n == "EMPTY_TUPLE":
            stack.append(())
        elif n == "EMPTY_DICT":
            stack.append({})
        elif n in ["BINPUT", "LONG_BINPUT"]:
            memo[a] = stack[-1]
        elif n in ["BINGET", "LONG_BINGET"]:
            stack.append(memo[a])
        elif n == "GLOBAL":
            check(
                a in ("collections OrderedDict", "torch._utils _rebuild_tensor_v2", "torch FloatStorage"),
                "unexpected global",
            )
            stack.append(("name", a))
        elif n == "TUPLE":
            stack.append(group())
        elif n in ["TUPLE1", "TUPLE2", "TUPLE3"]:
            count = int(n[-1])
            stack[-count:] = [tuple(stack[-count:])]
        elif n == "BINPERSID":
            tag, kind, key, loc, numel = stack.pop()
            check(
                (tag, kind, loc) == ("storage", ("name", "torch FloatStorage"), "cpu")
                and key.isdecimal()
                and 0 < numel < 100_000_000,
                (tag, kind, loc, key, numel),
            )
            stack.append((key, numel))
        elif n == "REDUCE":
            args = stack.pop()
            tag = stack.pop()
            if tag == ("name", "collections OrderedDict") and args == ():
                stack.append({})
            elif tag == ("name", "torch._utils _rebuild_tensor_v2"):
                (key, numel), offset, size, stride, grad, hooks = args
                check(grad is False and hooks == {} and len(size) == len(stride) and offset >= 0, "bad tensor")
                check(
                    all(
                        d > 0 and (d == 1 or step == math.prod(size[idx + 1 :]))
                        for idx, (d, step) in enumerate(zip(size, stride))
                    ),
                    ("non-contiguous", size, stride),
                )
                check(offset + math.prod(size) <= numel, "storage size")
                stack.append((key, numel, offset, size))
            else:
                raise ValueError("unsupported reduction")
        elif n == "SETITEM":
            value = stack.pop()
            key = stack.pop()
            stack[-1][key] = value
        elif n == "SETITEMS":
            items = group()
            check(len(items) % 2 == 0, "unpaired items")
            for key, value in zip(items[::2], items[1::2]):
                stack[-1][key] = value
        elif n == "BUILD":
            md = stack.pop()
            check(isinstance(md, dict) and list(md) == ["_metadata"], "metadata")
        elif n == "STOP":
            check(len(stack) == 1 and not marks, "stack")
            return stack[0]
        else:
            raise ValueError(n)
    raise ValueError("missing STOP")


def convert(src, out):
    """Repack contiguous little-endian F32 tensors without changing weight values."""
    with zipfile.ZipFile(src) as archive:
        (prefix,) = [name[: -len("data.pkl")] for name in archive.namelist() if name.endswith("/data.pkl")]
        check(archive.read(prefix + "byteorder") == b"little", "Unexpected byte order")
        tree = metadata(archive.read(prefix + "data.pkl"))
        if src.suffix == ".pth":
            tensors = {
                group + "." + name: tensor for group, layer in tree.items() for name, tensor in layer.items()
            }
            check(len(tensors) == 548, "Unexpected Kokoro tensor count")
        else:
            tensors = {"voice": tree}
            check(tree[-1] == (510, 1, 256), "Unexpected voice shape")
        fields = {}
        total = 0
        for name, (_, _, _, shape) in sorted(tensors.items()):
            end = total + 4 * math.prod(shape)
            fields[name] = dict(dtype="F32", shape=shape, data_offsets=[total, end])
            total = end
        header = json.dumps(fields, separators=(",", ":")).encode("utf-8")
        header += b" " * (-len(header) % 8)
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        for name in fields:
            key, numel, offset, shape = tensors[name]
            blob = archive.read(prefix + "data/" + key)
            check(len(blob) == numel * 4, "Unexpected F32 storage size")
            out.write(blob[offset * 4 : (offset + math.prod(shape)) * 4])


def prepare(root, offline):
    # Fail before downloading anything if the directory contains a different model.
    missing = set()
    for name, pin in {**SOURCES, **OUTPUTS}.items():
        path = root / name
        if path.exists() or path.is_symlink():
            verify(path, *pin[-2:])
        elif offline and name in SOURCES:
            raise FileNotFoundError(f"Missing pinned source in offline mode: {path}")

        else:
            missing.add(path)

    for name, (url, size, sha) in SOURCES.items():
        path = root / name
        if path in missing:
            print("Downloading", name, flush=True)
            stage(path, lambda out: download(out, url, size), size, sha)
        if path.suffix in (".pt", ".pth"):
            target = path.with_suffix(".safetensors")
            if target in missing:
                print("Converting", name, flush=True)
                stage(target, lambda out: convert(path, out), *OUTPUTS[target.relative_to(root).as_posix()])
    print(f"Verified {len(SOURCES)} source files and {len(OUTPUTS)} conversions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_ROOT, help=f"Default: {DEFAULT_ROOT}")
    parser.add_argument("--offline", action="store_true", help="Use existing publisher files only")
    args = parser.parse_args()
    try:
        prepare(args.weights_dir, args.offline)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Voice preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
