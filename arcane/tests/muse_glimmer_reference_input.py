#!/usr/bin/env python3
"""Build a teacher-forced llama.cpp input from a local Muse GPU verification report."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from verify_muse_glimmer_stage1 import CODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=Path(__file__).resolve().parents[1] / "build/arcane_tokenizer")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if report["model"] != args.model.name:
        parser.error("The model and report refer to different files")
    case = report["cases"]["code"]
    reply = subprocess.run([args.tokenizer, args.model], text=True, capture_output=True, check=True,
                           input="TC low user:" + CODE.encode().hex() + "\nQ\n", timeout=30)
    prompt = list(map(int, reply.stdout.splitlines()[1].split()[2:]))
    ids = case["ids"]
    digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    if len(prompt) != case["prompt_tokens"] or digest != case["sha256"]:
        parser.error("Prompt length or generated token digest changed")
    print(len(prompt), len(ids), *prompt, *ids)


if __name__ == "__main__":
    main()
