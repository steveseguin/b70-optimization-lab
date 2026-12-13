"""Replay greedy IDs checked with FP32 dequantized weights and FP16 KV on CPU."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path


# Exercise one row, the partial SIMD tile, multiple tiles, and chat with EOS.
PROMPTS = (
    "9707",
    "785 6722 315 9625 374",
    "16 11 220 17 11 220 18 11 220 19 11 220 20 11 220 21 11 220 22 11 220 23 11",
    "7985 458 3110 315 264 13027 729 429 11367 1378 7546 2750 13",
    "151644 8948 198 2610 525 264 10950 17847 13 151645 198 151644 872 198 3838 374 "
    "220 17 488 220 17 30 21806 304 825 11652 13 151645 198 151644 77091 198",
)
GOLDEN = {
    # Qwen/Qwen2.5-0.5B-Instruct-GGUF, Q8_0
    "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e": (
        "271 40 1079 4460 311 1855 264 2025 429 646 1477 279 7192 897 304 264",
        "12095 13 1084 374 279 7772 3283 304 4505 323 279 2086 7772 304 279 1879",
        "220 24 11 220 16 15 11 220 16 16 11 220 16 17 11 220",
        "576 729 1265 1896 1378 5977 11 1565 64 63 323 1565 65 7808 323 470",
        "17 488 220 17 16819 220 19 13 151645",
    ),
    # unsloth/Qwen3-0.6B-GGUF, Q4_K_M
    "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a": (
        "397 522 1983 397 15527 397 262 366 71 16 29 20166 311 279 1845 690",
        "12095 13 576 6722 315 9625 374 1083 279 6722 315 279 5429 315 9625 13",
        "220 24 11 220 16 15 11 220 16 16 11 220 16 17 11 220",
        "576 729 1265 387 6941 912 11 323 432 1265 614 264 5733 2598 912 408",
        "151667 198 32313 11 279 1196 374 10161 11 330 3838 374 220 17 488 220",
    ),
}


def check(engine, model):
    with model.open("rb") as f:
        expected = GOLDEN.get(hashlib.file_digest(f, "sha256").hexdigest())
    if not expected:
        raise ValueError(f"Unrecognized GGUF hash for {model}")
    cmd = [engine, "--model", model, "--ctx", "512"]
    rejected = subprocess.run(cmd + ["--cards", "0,1", "--print-dispatch"], capture_output=True, timeout=30)
    if rejected.returncode != 2 or b"Xe-LPG" not in rejected.stderr:
        raise AssertionError("Expected the Xe-LPG build to reject multi-GPU dispatch")
    requests = "".join(f"F {p}\nG 16\nR\n" for p in PROMPTS) + "Q\n"
    output = subprocess.run(cmd + ["--serve"], input=requests, stdout=subprocess.PIPE,
                            text=True, timeout=180, check=True).stdout
    if "@@ERR" in output or "kv=f16" not in output or output.count("@@OK") != len(PROMPTS):
        raise AssertionError(output)
    actual = tuple(" ".join(re.findall(r"^@@(?:TOK|EOS) (\d+)", part, re.M))
                   for part in output.split("@@DONE")[:-1])
    if actual != expected:
        raise AssertionError(f"{model.name}: got {actual}, expected {expected}")
    print(f"{model.name!a} passed {len(actual)} prompts and {sum(len(x.split()) for x in actual)} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.models:
        check(args.engine.resolve(), path)
