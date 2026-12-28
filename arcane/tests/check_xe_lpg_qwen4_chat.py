"""Check the isolated Qwen4 Desktop worker against the pinned Xe-LPG CPU transcripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from check_xe_lpg_qwen4 import ORACLE
from check_xe_lpg_images import QWEN4_PROBE


def context_requests(cap, row):
    # Probe overflow first and recover in the same worker. The rejected request must
    # not change the position. Later F commands deliberately continue without R.
    ids = row["input"]
    if len(ids) != 2044 or not row["checkpoints"]:
        raise ValueError("Missing long prompt or independent predictions")
    def feed(values):
        return "F " + " ".join(map(str, values))

    requests = ["R", feed([ids[0]] * (cap + 1))]
    if cap == 2048:
        requests.append("TC 0 user:" + row["prompt"].encode("utf-8").hex())
        # Fresh full prefill followed by a cached repeat across a reset.
        requests += [feed(ids), "G2 4", "R", feed(ids), "G2 4", "R"]
    previous = 0
    for length, _ in row["checkpoints"]:
        if length > cap:
            break
        if not previous < length < len(ids):
            raise ValueError("Invalid checkpoint order")
        requests.append(feed(ids[previous:length]))
        previous = length
    if cap == 2048:
        requests += [feed(ids[previous:]), "G2 4"]
    elif previous != cap:
        raise ValueError("Missing exact context boundary checkpoint")
    # After a full context or near-full generation, verify reset and short chat.
    return requests


def check_context(output, cap, row):
    lines = iter(output.strip().splitlines())

    def expect(pattern):
        line = next(lines, "")
        match = re.fullmatch(pattern, line)
        if not match:
            raise ValueError(f"Expected {pattern}, got {line[:128]}")
        return match

    def fed(n, prediction, reused=0):
        match = expect(r"@@FED (\d+) (\d+) [\d.]+ restored=(\d+) eval=(\d+) restore_ms=[\d.]+")
        actual = tuple(map(int, match.groups()))
        if actual != (n, prediction, reused, n - reused):
            raise ValueError(f"Input count {n}, expected ID {prediction} and {reused} reused, got {actual}")

    def completion():
        for token in row["output"]:
            if token == row["eos"]:
                expect(f"@@EOS {token}")
                break
            expect(f"@@TOK {token}")
        else:
            raise ValueError("Reference must include the end of turn")
        expect(r"@@DONE " + str(row["output"].index(row["eos"])) + r" [\d.]+")

    expect("@@OK")
    expect(rf"@@ERR bad_request prompt of {cap+1} tokens does not fit the context \({cap} positions left\)")
    if cap == 2048:
        prompt = expect(r"@@CHAT ([\d,]+) (.+)")
        if (row["eos"] not in list(map(int, prompt[1].split(",")))
                or list(map(int, prompt[2].split())) != row["input"]):
            raise ValueError("Native chat template or stop IDs changed")
        for reused in (0, len(row["input"])):
            fed(len(row["input"]), row["output"][0], reused)
            completion()
            expect("@@OK")
    previous = count = 0
    for length, prediction in row["checkpoints"]:
        if length > cap:
            break
        fed(length - previous, prediction)
        previous = length
        count += 1
    if cap == 2048:
        fed(len(row["input"]) - previous, row["output"][0])
        completion()
    if list(lines):
        raise ValueError("Unexpected context transcript tail")
    print("PASS", cap, "context,", count, "serial CPU predictions and overflow rejection")


def verify(engine, model, ctx=512, check_long=False):
    cap = min(ctx, 2048)
    report = json.loads(engine.with_name("images.json").read_text(encoding="utf-8"))
    with engine.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (report["exe_sha256"] != digest or report["failures"] or report["list_only"]
            or report["device"] != "arl-s" or report["required"] != list(QWEN4_PROBE)
            or report["compiled"] < 48 or len(report["selected"]) != report["compiled"]
            or any(x["matrix"] or x["returncode"] for x in report["selected"])):
        raise ValueError("Expected a passing arl-s offline report for this worker")
    data = json.loads(ORACLE.read_text(encoding="utf-8"))
    second = model.with_name(model.name.replace("00001-of-00002", "00002-of-00002"))
    for path, expected in zip((model, second), data["gguf_sha256"], strict=True):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong model or shard {path.name}")
    # Replay the longest chat across a reset. Require actual prefix reuse and identical output.
    chats = data["chats"]
    repeat = max(chats, key=lambda r: len(r["input"]))
    rows = data["cases"] + chats + [repeat]
    requests = []
    if check_long:
        long_row = json.loads(ORACLE.with_name("xe_lpg_qwen4_context.json").read_text(encoding="utf-8"))
        requests = context_requests(cap, long_row)
    for row in rows:
        requests.append("R")
        if row in data["chats"]:
            requests.append("TC 0 user:" + row["prompt"].encode("utf-8").hex())
        requests.append("F " + " ".join(map(str, row["input"])))
        requests.append("G2 " + str(len(row["output"])))
    requests.append("Q")
    cmd = [engine, "--model", model, "--card", "0", "--ctx", str(ctx), "--kv", "f16", "--temp", "0", "--serve"]
    result = subprocess.run(cmd, input="\n".join(requests) + "\n", text=True, stdout=subprocess.PIPE,
                            env={k: v for k, v in os.environ.items() if not k.startswith("B70_")}, timeout=420 if check_long else 240)
    output = result.stdout
    print(output, flush=True)
    result.check_returncode()
    caps = next(line for line in output.splitlines() if line.startswith("@@CAP "))
    if not {"g2=1", "host_cache=1", "sampling=0", "vision=0", "json_schema=0"} <= set(caps.split()):
        raise ValueError("Unexpected preview capabilities")
    if check_long:
        # Keep normal checks strict. Separate the one intentional overflow and the
        # long prompts from the existing short tests using the first reference feed.
        boundary = f"@@OK\n@@FED {len(rows[0]['input'])} {rows[0]['output'][0]} "
        start = output.index("@@OK\n")
        stop = output.index(boundary, start)
        check_context(output[start:stop], cap, long_row)
        output = output[:start] + output[stop:]
    saved = re.findall(r"^@@FED .* restored=(\d+) ", output, re.M)
    if len(saved) != len(rows) or int(saved[-1]) <= 0:
        raise ValueError("Missing prompt reuse on repeated chat")
    ready = next(line for line in output.splitlines() if line.startswith("@@READY "))
    if ("@@ERR" in output or output.count("@@OK") != len(rows)
            or not {"arch=qwen4exp", "kv=f16", "slots=1", f"ctx={cap}", "mtp=0", "mode=lossless",
                    "native_text_chat=qwen4exp", "spec=none"} <= set(ready.split())):
        raise ValueError("Unexpected serve state")
    prompts = re.findall(r"^@@CHAT [^ ]+ (.*)$", output, re.M)
    for row, text in zip(chats + [repeat], prompts, strict=True):
        if list(map(int, text.split())) != row["input"]:
            raise ValueError(f"Chat template changed for {row['name']}")
    count = 0
    for row, part in zip(rows, output.split("@@DONE")[:-1], strict=True):
        predicted = list(map(int, re.findall(r"^@@(?:TOK|EOS) (\d+)$", part, re.M)))
        if predicted != row["output"]:
            raise ValueError(f"{row['name']}: got {predicted}, expected {row['output']}")
        count += len(predicted)
    print("PASS", len(chats), "chat templates,", len(rows)-1, "requests,", count-len(repeat["output"]),
          "greedy IDs, plus", len(repeat["output"]), "repeated IDs with", saved[-1], "tokens restored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--ctx", type=int, choices=(512, 1024, 2048, 4096), default=512,
                        help="Worker request. 4096 also checks clamping to the 2048 dense limit.")
    parser.add_argument("--check-context", action="store_true",
                        help="Check CPU predictions at prefix boundaries and reject an oversized prompt")
    args = parser.parse_args()
    verify(args.engine.resolve(strict=True), args.model.resolve(strict=True), args.ctx, args.check_context)
