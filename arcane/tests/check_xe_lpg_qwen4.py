"""Replay explicit token IDs from the pinned CPU reference against the standalone Qwen4 Xe-LPG probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from check_xe_lpg_qwen4_embedding import inspect

ORACLE = Path(__file__).with_name("xe_lpg_qwen4_reference.json")


def compare(rows, log):
    inputs = re.findall(r"^INPUT ((?:\d+ *)+)$", log, re.M)
    outputs = re.findall(r"^TTFT [0-9.eE+-]+ OUTPUT ((?:\d+ *)+)$", log, re.M)
    if len(inputs) != len(rows) or len(outputs) != len(rows):
        raise ValueError("Expected one input and one generation per reference")
    hits = 0
    for row, inputs_raw, output in zip(rows, inputs, outputs, strict=True):
        if list(map(int, inputs_raw.split())) != row["input"]:
            raise ValueError("Probe evaluated a different prompt")
        expected = row["output"]
        got = list(map(int, output.split()))
        same = 0
        for left, right in zip(expected, got):
            if left != right:
                break
            same += 1
        hits += same
        print(row["name"], "greedy prefix", same, "of", len(expected))
        if got != expected:
            print("Expected", expected, "observed", got)
    if hits != sum(len(x["output"]) for x in rows) or any(
        len(o.split()) != len(r["output"]) for o, r in zip(outputs, rows, strict=True)
    ):
        raise ValueError("Greedy IDs differ from independent CPU inference")
    print("PASS", hits, "greedy IDs")


def chat_inputs(engine, model, cases, env):
    """The production tokenizer may format a prompt without admitting the model for GPU execution."""
    for case in cases:
        text = subprocess.check_output(
            [engine, "--model", model, "--tokenize-only", "--chat", case["prompt"], "--no-think"],
            text=True, env=env, timeout=60)
        tokens = re.fullmatch(r"TOKENS (\d+(?:,\d+)*)\s*", text)
        if not tokens or list(map(int, tokens[1].split(","))) != case["input"]:
            raise ValueError(f"Chat template changed for {case['name']}")
    print("PASS", len(cases), "chat prompts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--chat-engine", type=Path,
                        help="Also test seven no-thinking chats formatted by this worker's CPU-only tokenizer")
    parser.add_argument("--chunk-mib", type=int, choices=(1, 2, 4, 8, 16, 32, 64),
                        help="Test this chunk size with a probe built using --staging-study")
    parser.add_argument("--pipeline", action="store_true", help="Overlap reads and uploads (requires --chunk-mib)")
    args = parser.parse_args()
    if args.pipeline and not args.chunk_mib:
        parser.error("--pipeline requires --chunk-mib")
    data = json.loads(ORACLE.read_text(encoding="utf-8"))
    if args.log.exists():
        parser.error("Choose a new log")
    files = [args.model, args.model.with_name(args.model.name.replace("00001-of-00002", "00002-of-00002"))]
    for path, digest in zip(files, data["gguf_sha256"], strict=True):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong model or shard {path}")
    print("Embedding sample", inspect(files[1]), flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
    rows = data["cases"]
    if args.chat_engine:
        chat_inputs(args.chat_engine.resolve(), args.model.resolve(), data["chats"], env)
        rows = rows + data["chats"]
    if args.chunk_mib:
        env["B70_XE_LPG_QWEN4_CHUNK_MIB"] = str(args.chunk_mib)
        env["B70_XE_LPG_QWEN4_PIPELINE"] = str(int(args.pipeline))
    prompts = ["ids:" + ",".join(map(str, row["input"])) for row in rows]
    with args.log.open("xb") as stream:
        result = subprocess.run([args.probe.resolve(), args.model.resolve(), str(data["limit"]), *prompts],
                                stderr=stream, env=env)
    text = args.log.read_text(encoding="utf-8", errors="replace")
    print(text, file=sys.stderr)
    result.check_returncode()
    if args.chunk_mib:
        expected = f"STREAM_BYTES 23991738368 CHUNK_BYTES {args.chunk_mib << 20} PIPELINE {int(args.pipeline)}"
        if expected not in text.splitlines():
            raise ValueError("Staging configuration or uploaded byte count changed")
    compare(rows, text)


if __name__ == "__main__":
    main()
