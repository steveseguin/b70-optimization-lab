"""Check a staged Windows build without a GPU or the oneAPI developer PATH."""

import argparse
from binascii import hexlify
import os
from pathlib import Path
import re
import subprocess


def check(folder, model):
    engine = folder / "arcane.exe"
    if not engine.samefile(folder / "b70_engine.exe"):
        raise AssertionError("The legacy name must be a hard link to arcane.exe")

    windows = Path(os.environ["SystemRoot"])
    env = dict(os.environ, PATH=f"{windows / 'System32'};{windows}")
    # Compare Windows command-line conversion with a byte-exact UTF-8 pipe.
    prompt = "Hello, café 世界"
    output = subprocess.check_output(
        [engine, "--model", model, "--tokenize-only", "--prompt", prompt],
        env=env, timeout=60)
    tokens = re.fullmatch(rb"TOKENS (\d+(?:,\d+)*)\n", output)
    if not tokens:
        raise AssertionError(f"Unexpected engine output {output!r}")
    request = b"E " + hexlify(prompt.encode("utf-8")) + b"\nQ\n"
    reply = subprocess.check_output(
        [folder / "arcane_tokenizer.exe", model], input=request, env=env, timeout=60)
    expected = b"@@READY tokenizer\n@@IDS " + tokens[1].replace(b",", b" ") + b"\n@@BYE\n"
    if reply != expected:
        raise AssertionError(f"Expected {expected!r}, got {reply!r}")
    print("Windows startup, hard link, UTF-8 token IDs and tokenizer framing passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    check(args.folder.resolve(), args.model.resolve())
