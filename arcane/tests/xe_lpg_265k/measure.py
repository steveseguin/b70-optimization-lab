"""Fresh Windows worker timing. No remote server, payload or shared cache."""

import argparse
import hashlib
import json
import os
import subprocess
import threading
import time

import psutil
from pathlib import Path

PROMPTS = {
    "prose": "Write a detailed explanation of how sailors used the stars for navigation. Give three examples in complete sentences. Begin with the explanation.",
    "code": "Write a Python program implementing a small in-memory database with indexes, transactions and unit tests. Include detailed comments. Output the code only.",
    "long": "Explain how to use this record and implement a complete Python reader for it.\n"
    + "".join(
        f"sample {i}: north, quality good, received Tuesday\n" for i in range(24)
    ),
}


def measure(exe, model, case, stderr, *, context=32768, limit=64, timeout=210):
    """One worker per request. Feed-to-DONE excludes load and tokenization."""
    prompt = PROMPTS[case]
    cmd = [
        exe,
        "--model",
        model,
        "--card",
        "0",
        "--ctx",
        str(context),
        "--kv",
        "f16",
        "--temp",
        "0",
        "--serve",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
    for flag in ("B70_XE_LPG_QWEN4_SORTED", "B70_XE_LPG_QWEN4_FULL"):
        if flag in os.environ:
            env[flag] = os.environ[flag]
    worker = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
    start = time.perf_counter()
    with (
        Path(stderr).open("xb") as log,
        subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            text=True,
        ) as p,
    ):
        timer = threading.Timer(timeout, p.kill)
        timer.start()
        try:

            def read(message=None, prefix=None):
                if message:
                    print(message, file=p.stdin, flush=True)
                line = p.stdout.readline().strip()
                if (
                    not line
                    or line.startswith("@@ERR")
                    or (prefix and not line.startswith(prefix))
                ):
                    raise ValueError(f"expected {prefix}, got {line!r}, see {stderr}")
                return line

            cap = read(prefix="@@CAP ")
            ready = read(prefix="@@READY ")
            load = time.perf_counter() - start
            fields = dict(
                field.split("=", 1) for field in ready.split()[1:] if "=" in field
            )
            expected = dict(
                ctx=str(context),
                kv="f16",
                spec="none",
                mode="lossless",
                slots="1",
                tp="1",
                mtp="0",
            )
            if "g2=1" not in cap or any(
                fields.get(k) != v for k, v in expected.items()
            ):
                raise ValueError((cap, ready))
            if "native_text_chat" in fields:
                effort = "low" if fields["arch"] == "muse-glimmer" else "0"
                chat = read(f"TC {effort} user:" + prompt.encode().hex(), "@@CHAT ")
                _, stops, ids = chat.split(" ", 2)
                stops = stops.replace(",", " ")
            elif fields["arch"] == "gemma4":

                def encode(s, special=False):
                    return read(
                        ("E " if special else "E0 ") + s.encode().hex(), "@@IDS "
                    )[6:]

                ids = " ".join(
                    [
                        encode("<bos>", True),
                        encode("<|turn>", True),
                        encode("user\n"),
                        encode(prompt),
                        encode("<turn|>", True),
                        encode("\n"),
                        encode("<|turn>", True),
                        encode("model\n"),
                    ]
                )
                stops = encode("<turn|>", True) + " " + fields["eos"]
            else:
                raise ValueError(ready)

            start = time.perf_counter()
            fed = read("F " + ids, "@@FED ").split()
            n = int(fed[1])
            if (
                n != len(ids.split())
                or "restored=0" not in fed
                or "eval=" + str(n) not in fed
            ):
                raise ValueError(fed)
            print(f"G2 {limit} {stops}", file=p.stdin, flush=True)
            tokens, eos = [], False
            while True:
                line = read()
                if line.startswith("@@TOK "):
                    if not tokens:
                        first = time.perf_counter()
                    tokens.append(int(line.split()[1]))
                elif line.startswith("@@EOS "):
                    eos = True
                elif line.startswith("@@DONE "):
                    end = time.perf_counter()
                    break
                else:
                    raise ValueError(line)
            steps = len(tokens) - 1 + int(eos)
            if steps < 1 or int(line.split()[1]) != len(tokens):
                raise ValueError(line)
            mem = psutil.Process(p.pid).memory_info()
            read("Q", "@@BYE")
            if p.wait(timeout=10):
                raise ValueError("worker exit")
            return dict(
                arch=fields["arch"],
                worker=worker,
                case=case,
                context=context,
                loadSec=round(load, 3),
                promptTokens=n,
                promptMs=float(fed[3]),
                firstTokenMs=round((first - start) * 1000, 3),
                decodeSteps=steps,
                decodeMs=float(line.split()[2]),
                outputTokens=len(tokens),
                elapsedMs=round((end - start) * 1000, 3),
                peakWorkingSet=mem.peak_wset,
                peakCommit=mem.peak_pagefile,
                ids=tokens,
            )
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("case", choices=PROMPTS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.name != "nt" or args.output.exists():
        parser.error("Use Windows and a new output path")
    data = measure(
        args.engine.resolve(strict=True),
        args.model.resolve(strict=True),
        args.case,
        args.output.with_suffix(".stderr.log"),
    )
    with args.output.open("x", encoding="utf8") as dest:
        json.dump(data, dest, indent=2)
    print(
        "prompt",
        data["promptTokens"] * 1000 / data["promptMs"],
        "decode",
        data["decodeSteps"] * 1000 / data["decodeMs"],
    )
