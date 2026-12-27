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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(ORACLE.read_text(encoding="utf-8"))
    if args.log.exists():
        parser.error("Choose a new log")
    files = [args.model, args.model.with_name(args.model.name.replace("00001-of-00002", "00002-of-00002"))]
    for path, digest in zip(files, data["gguf_sha256"], strict=True):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong model or shard {path}")
    print("Embedding sample", inspect(files[1]), flush=True)
    prompts = ["ids:" + ",".join(map(str, row["input"])) for row in data["cases"]]
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
    with args.log.open("xb") as stream:
        result = subprocess.run([args.probe.resolve(), args.model.resolve(), str(data["limit"]), *prompts],
                                stderr=stream, env=env)
    text = args.log.read_text(encoding="utf-8", errors="replace")
    print(text, file=sys.stderr)
    result.check_returncode()
    compare(data["cases"], text)


if __name__ == "__main__":
    main()
