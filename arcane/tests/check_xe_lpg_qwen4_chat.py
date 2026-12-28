"""Check the isolated Qwen4 Desktop worker against the pinned Xe-LPG CPU transcripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from check_xe_lpg_qwen4 import ORACLE
from check_xe_lpg_images import QWEN4_CHAT


def dense_control(engine, model, row):
    """Replay the identical dense prefix with the archived Windows 2K worker."""
    if hashlib.sha256(engine.read_bytes()).hexdigest() != "e289c53fb7f119e11e77a67516bc901ae3b2ba86959b4652cf607512cfea02b3":
        raise ValueError("Expected the original 2K preview worker")
    requests = ["R"]
    start = 0
    for length, _ in row["checkpoints"]:
        if length > 2048:
            break
        requests.append("F " + " ".join(map(str, row["input"][start:length])))
        start = length
    cmd = [engine, "--model", model, "--card", "0", "--ctx", "2048", "--kv", "f16", "--temp", "0", "--serve"]
    result = subprocess.run(cmd, input="\n".join(requests + ["Q"]) + "\n", text=True, stdout=subprocess.PIPE,
                            env={k: v for k, v in os.environ.items() if not k.startswith("B70_")}, timeout=300, check=True)
    print(result.stdout, flush=True)
    return control_predictions(result.stdout, row)


def control_predictions(output, row):
    lines = output.splitlines()
    if ("ctx=2048" not in lines[1].split() or lines[2] != "@@OK" or lines[-1] != "@@BYE"):
        raise ValueError("Unexpected dense control transcript")
    checkpoints = [(n, t) for n, t in row["checkpoints"] if n <= 2048]
    predictions = {}
    previous = 0
    for (n, cpu), line in zip(checkpoints, lines[3:-1], strict=True):
        count = n - previous
        match = re.fullmatch(rf"@@FED {count} (\d+) [\d.]+ restored=0 eval={count} restore_ms=[\d.]+", line)
        if not match:
            raise ValueError(f"Invalid dense control feed at {n}")
        predictions[n] = int(match[1])
        if predictions[n] != cpu and (n, cpu, predictions[n]) != (2042, 18, 248044):
            raise ValueError(f"New CPU disagreement in dense control at {n}")
        previous = n
    if previous != 2048:
        raise ValueError("Incomplete dense control")
    return predictions


def context_requests(cap, row):
    # Probe overflow first and recover in the same worker. The rejected request must
    # not change the position. Later F commands deliberately continue without R.
    ids = row["input"]
    if len(ids) != (2188 if cap > 2048 else 2044) or not row["checkpoints"]:
        raise ValueError("Missing long prompt or independent predictions")
    def feed(values):
        return "F " + " ".join(map(str, values))

    requests = ["R", feed([ids[0]] * (cap + 1))]
    if cap >= 2048:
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
    if cap >= 2048:
        requests += [feed(ids[previous:]), "G2 4"]
    elif previous != cap:
        raise ValueError("Missing exact context boundary checkpoint")
    # After a full context or near-full generation, verify reset and short chat.
    return requests


def check_context(output, cap, row, control=None):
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
    if cap >= 2048:
        prompt = expect(r"@@CHAT ([\d,]+) (.+)")
        if (row["eos"] not in list(map(int, prompt[1].split(",")))
                or list(map(int, prompt[2].split())) != row["input"]):
            raise ValueError("Native chat template or stop IDs changed")
        for reused in (0, len(row["input"])):
            fed(len(row["input"]), row["output"][0], reused)
            completion()
            expect("@@OK")
    previous = count = differences = 0
    for length, prediction in row["checkpoints"]:
        if length > cap:
            break
        expected = control.get(length, prediction) if control else prediction
        fed(length - previous, expected)
        if expected != prediction:
            differences += 1
            print(f"CPU difference at {length}: CPU={prediction} dense_control={expected} candidate={expected}")
        previous = length
        count += 1
    if cap >= 2048:
        fed(len(row["input"]) - previous, row["output"][0])
        completion()
    if list(lines):
        raise ValueError("Unexpected context transcript tail")
    if control:
        print("PASS", len(control), "paired dense predictions and", count-len(control), "later CPU predictions")
    print("PASS", cap, "context and overflow rejection,", count-differences, "of", count, "serial CPU predictions")


def verify_files(engine, model):
    report = json.loads(engine.with_name("images.json").read_text(encoding="utf-8"))
    with engine.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (report["exe_sha256"] != digest or report["failures"] or report["list_only"]
            or report["device"] != "arl-s" or report["required"] != list(QWEN4_CHAT)
            or report["compiled"] < 54 or len(report["selected"]) != report["compiled"]
            or any(x["matrix"] or x["returncode"] for x in report["selected"])):
        raise ValueError("Expected a passing arl-s offline report for this worker")
    data = json.loads(ORACLE.read_text(encoding="utf-8"))
    second = model.with_name(model.name.replace("00001-of-00002", "00002-of-00002"))
    for path, expected in zip((model, second), data["gguf_sha256"], strict=True):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong model or shard {path.name}")
    return data


def verify(engine, model, ctx=32768, check_long=False, baseline=None):
    cap = min(ctx, 32768)
    data = verify_files(engine, model)
    # Replay the longest chat across a reset. Require actual prefix reuse and identical output.
    chats = data["chats"]
    repeat = max(chats, key=lambda r: len(r["input"]))
    rows = data["cases"] + chats + [repeat]
    requests = []
    control = None
    long_row = None
    if check_long:
        fixture = "xe_lpg_qwen4_sparse.json" if cap > 2048 else "xe_lpg_qwen4_context.json"
        long_row = json.loads(ORACLE.with_name(fixture).read_text(encoding="utf-8"))
        if baseline:
            control = dense_control(baseline, model, long_row)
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
    check_transcript(output, data, cap, long_row, control)


def check_transcript(output, data, cap, long_row=None, control=None):
    chats = data["chats"]
    repeat = max(chats, key=lambda r: len(r["input"]))
    rows = data["cases"] + chats + [repeat]
    caps = next(line for line in output.splitlines() if line.startswith("@@CAP "))
    if not {"g2=1", "host_cache=1", "sampling=0", "vision=0", "json_schema=0"} <= set(caps.split()):
        raise ValueError("Unexpected preview capabilities")
    if long_row:
        # Keep normal checks strict. Separate the one intentional overflow and the
        # long prompts from the existing short tests using the first reference feed.
        boundary = f"@@OK\n@@FED {len(rows[0]['input'])} {rows[0]['output'][0]} "
        start = output.index("@@OK\n")
        stop = output.index(boundary, start)
        check_context(output[start:stop], cap, long_row, control)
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
    parser.add_argument("--ctx", type=int, choices=(512, 1024, 2048, 4096, 8192, 16384, 32768, 65536), default=32768,
                        help="Worker request. 65536 also checks clamping to the 32768 preview limit.")
    parser.add_argument("--check-context", action="store_true",
                        help="Check CPU predictions at prefix boundaries and reject an oversized prompt")
    parser.add_argument("--dense-control", type=Path,
                        help="Also run the archived 2K worker. Require identical dense IDs including its known "
                             "CPU difference at 2042. Later predictions must match the serial CPU.")
    args = parser.parse_args()
    if args.dense_control and (not args.check_context or args.ctx <= 2048):
        parser.error("--dense-control needs --check-context and context above 2048")
    verify(args.engine.resolve(strict=True), args.model.resolve(strict=True), args.ctx, args.check_context, args.dense_control)
