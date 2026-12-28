"""Opt-in full-window test of the private Windows Xe1 Qwen4 chat worker.

One fresh 32760-token lookup. Feed successive chunks without resets so the
worker visits every position and reports progress. This can take many minutes.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import threading
import time

from check_xe_lpg_qwen4_chat import verify_files


def make_prompt(encode, target):
    # Keep the useful fact near the start, separated from the question by
    # enough unrelated assignments to require the model's sparse indexer.
    def record(i):
        area = ("south", "lower", "upper", "north", "west", "main", "east")[i % 7]
        place = ("lane", "hall", "aisle", "wing", "annex")[i % 5]
        return f"Worker {i:03d} was assigned locker {120+i} in the {area} {place}.\n"

    header = ("Look up the locker number for a name in this warehouse log. Each person has one assigned locker.\n"
              "Avery Quinn was assigned locker 47 in the east hall.\n")
    question = "\nWhat is Avery Quinn's locker number? Answer only with the two digits."
    records = 1728
    for _ in range(12):
        prefix = header + "".join(record(i+1) for i in range(records))
        ids = encode(prefix + question)
        gap = target - len(ids)
        if gap == 0:
            return ids
        if 4 <= gap <= 28:
            # Adding text between line breaks can also change how the
            # tokenizer groups adjacent newlines. Correct for that change.
            padded = encode(prefix + " OK"*gap + question)
            padding = gap + target - len(padded)
            if len(padded) == target:
                return padded
            if padding > 0:
                padded = encode(prefix + " OK"*padding + question)
                if len(padded) == target:
                    return padded
            raise ValueError("Unexpected padding length")
        records += (gap-4) // 20
    raise ValueError("Cannot construct the exact prompt length")


def run(engine, model):
    verify_files(engine, model)
    cmd = [engine, "--model", model, "--card", "0", "--ctx", "32768", "--kv", "f16", "--temp", "0", "--serve"]
    start = time.monotonic()
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env={k: v for k, v in os.environ.items() if not k.startswith("B70_")}) as worker:
        def receive(pattern, command=None):
            if command:
                print(command, file=worker.stdin, flush=True)
            line = worker.stdout.readline().strip()
            match = re.fullmatch(pattern, line)
            if not match:
                raise ValueError(f"Expected {pattern}, got {line[:128]}")
            if not line.startswith("@@CHAT "):
                print(line, flush=True)
            return match

        def encode(text):
            response = receive(r"@@CHAT ([\d,]+) (.+)", "TC 0 user:" + text.encode().hex())
            if "248046" not in response[1].split(","):
                raise ValueError("Missing chat EOS")
            return list(map(int, response[2].split()))

        def feed(ids):
            reply = receive(r"@@FED (\d+) (\d+) ([\d.]+) restored=0 eval=(\d+) restore_ms=[\d.]+",
                            "F " + " ".join(map(str, ids)))
            if int(reply[1]) != len(ids) or int(reply[4]) != len(ids):
                raise ValueError("Unexpected number of evaluated tokens")
            return float(reply[3])

        timeout = threading.Timer(3600, worker.kill)
        timeout.start()
        try:
            receive(r"@@CAP .*")
            ready = receive(r"@@READY .*")
            if not {"ctx=32768", "kv=f16", "mode=lossless", "spec=none", "slots=1",
                    "native_text_chat=qwen4exp"} <= set(ready[0].split()):
                raise ValueError("Unexpected worker configuration")
            print(f"load_s={time.monotonic()-start:.3f}", flush=True)
            ids = make_prompt(encode, 32760)
            print("prompt_checksum", hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest(), flush=True)
            receive("@@OK", "R")
            elapsed = 0
            for offset in range(0, len(ids), 1024):
                part = ids[offset:offset+1024]
                elapsed += feed(part)
                print(f"position={offset+len(part)} prefill_s={elapsed/1000:.3f}", flush=True)
            print("G2 8", file=worker.stdin, flush=True)
            output = []
            for _ in range(10):
                reply = receive(r"@@(TOK|EOS|DONE) (\d+)(?: .+)?")
                if reply[1] == "DONE":
                    break
                output.append(int(reply[2]))
            else:
                raise ValueError("Missing completion")
            # Probe remaining capacity without changing the sequence, fill
            # the last positions, then require rejection and a clean reset.
            error = r"@@ERR bad_request prompt of 9 tokens does not fit the context \((\d+) positions left\)"
            left = int(receive(error, "F" + " 198"*9)[1])
            if not 0 <= left <= 8:
                raise ValueError("Incorrect context accounting")
            if left:
                feed([198]*left)
            receive(r"@@ERR bad_request prompt of 1 tokens does not fit the context \(0 positions left\)", "F 198")
            receive("@@OK", "R")
            feed(ids[:8])
            receive("@@BYE", "Q")
            if worker.wait(timeout=30):
                raise RuntimeError("Worker failed on exit")
            print(f"PASS all 32768 positions, overflow rejection and reset, prefill_tps={len(ids)*1000/elapsed:.2f}")
            if output != [19, 22, 248046]:
                raise ValueError(f"Expected 47 and EOS, got {output}")
            print("PASS early lookup 47 and EOS")
        finally:
            timeout.cancel()
            if worker.poll() is None:
                worker.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    run(args.engine.resolve(strict=True), args.model.resolve(strict=True))
