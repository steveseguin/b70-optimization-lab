"""Optional hardware checks using the user's local GGUFs, one fresh process per run."""

import argparse
import os
from pathlib import Path
import re
import subprocess

ARITHMETIC = "What is 9 times 7? Answer with just the number."
SERIES = "List the first twelve positive multiples of seven in order, separated by commas."


def chat(engine, model, prompt, limit, *extra, **flags):
    result = subprocess.run(
        [engine, "--model", model, "--card", "0", "--ctx", "512", "--mode", "lossless",
         "--kv", "f16", "--temp", "0", "--chat", prompt, "--gen", str(limit), *extra],
        env={**os.environ, **flags}, stdout=subprocess.PIPE, text=True, encoding="utf-8", check=True)
    print(model.name, flags, result.stdout, flush=True)
    ids = re.search(r"^TOKENS ([\d,]+)$", result.stdout, re.M)
    if not ids or "kv=f16" not in result.stdout or "mode=lossless" not in result.stdout:
        raise AssertionError("Missing token sequence or wrong inference mode")
    text = result.stdout.partition("\nTEXT ")[2].strip()
    if prompt == ARITHMETIC and text.splitlines()[-1:] != ["63"]:
        raise AssertionError(f"Wrong or truncated answer: {text!r}")
    return tuple(map(int, ids[1].split(",")))


def compare(engine, model, prompt, limit, flags, *extra):
    reference = None
    for state in "0110":
        tokens = chat(engine, model, prompt, limit, *extra, **{flag: state for flag in flags})
        if reference is None:
            reference = tokens
        if reference != tokens:
            raise AssertionError(f"Token drift for {model}: {tokens} != {reference}")
        if prompt == SERIES and len(tokens) != limit:
            raise AssertionError("Short decode")
    print(f"{model.name} {flags} matched {len(reference)} tokens across four processes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("--gemma", type=Path, nargs="+")
    cli.add_argument("--muse", type=Path)
    opts = cli.parse_args()
    if not opts.gemma and not opts.muse:
        cli.error("pass --gemma and/or --muse")
    exe = opts.engine.resolve()
    if b"Xe-LPG SIMD" not in subprocess.check_output([exe, "--help"]):
        cli.error("expected the Xe-LPG worker")
    tiles = "B70_XE_LPG_FULL_TILES"
    for gguf in opts.gemma or []:
        chat(exe, gguf, ARITHMETIC, 32)
        compare(exe, gguf, SERIES, 32, ("B70_XE_LPG_Q8_R4", tiles))
    if opts.muse:
        compare(exe, opts.muse, ARITHMETIC, 192, (tiles,), "--reasoning-effort", "low")
