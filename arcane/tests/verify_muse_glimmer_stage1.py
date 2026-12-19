#!/usr/bin/env python3
"""Opt-in Linux GPU correctness checks for the single-card Muse Q4_K text graph.

Run in the same oneAPI/Level Zero environment as Arcane. Every case uses
a fresh process with FP16 KV. Timing lines are diagnostics only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


FAULT = re.compile(r"Fault response|CAT error|engine reset|job timed out|GPU HANG|GPU coredump|GuC.*reset", re.I)
CODE = ("Write a Python function that parses an ISO-8601 date string without using the datetime module, "
        "validates month and day ranges including leap years, and returns a (year, month, day) tuple. "
        "Include docstrings and unit tests.")
PROMPTS = {
    "code": CODE,
    "math": ("A tank holds 1200 litres. Pipe A fills it in 6 hours, pipe B fills it in "
             "4 hours, and a drain empties it in 12 hours. If all three are opened at once "
             "on an empty tank, how long until it is full? Show every step of the working."),
    "prose": ("Write a short essay explaining to a general reader why a city might choose "
              "to replace street parking with protected bike lanes, covering the costs, "
              "the benefits, and the objections local shop owners usually raise."),
}


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "-b", "-o", "cat", "--no-pager", *args],
                                   text=True, timeout=15)


def check_health(cursor):
    entries = journal("--after-cursor=" + cursor)
    if FAULT.search(entries):
        raise RuntimeError("GPU fault\n" + "\n".join(line for line in entries.splitlines() if FAULT.search(line)))


def run(args, name, prompt, count, *, lookup=0, poison=False, sample=False):
    cmd = [str(args.engine), "--model", str(args.model), "--card", str(args.card), "--ctx", "12288",
           "--kv", "f16", "--mode", "lossless", "--lookup", str(lookup), "--gen", str(count),
           "--reasoning-effort", "low", "--chat", prompt]
    if sample:
        cmd += ["--temp", "0.7", "--top-k", "32", "--top-p", "0.92", "--seed", "531"]
    env = dict(os.environ, B70_GEMMA4_SWA_RING_POISON_OLD="nan" if poison else "off")
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise RuntimeError("Cannot monitor the kernel journal")
    print("START", name, flush=True)
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as proc:
            deadline = time.monotonic() + 300
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        check_health(cursor)
                        if time.monotonic() > deadline:
                            raise TimeoutError(name)
            finally:
                if proc.poll() is None:
                    proc.terminate()
        log.seek(0)
        output = log.read().decode(errors="replace")
    check_health(cursor)
    if proc.returncode:
        raise RuntimeError(f"{name} exited {proc.returncode}\n{output[-3000:]}")
    prefill = re.search(r"^PREFILL (\d+) tok .*", output, re.M)
    decode = re.search(r"^DECODE +\d+ tok .*", output, re.M)
    tokens = re.search(r"^TOKENS ([\d,]+)$", output, re.M)
    text = re.search(r"^TEXT (.*)", output, re.M | re.S)
    if not (prefill and decode and tokens and text and "kv=f16" in decode[0]):
        raise RuntimeError(f"Missing engine output for {name}\n{output[-2000:]}")
    ids = list(map(int, tokens[1].split(",")))
    if not 1 <= len(ids) <= count or (len(ids) < count and ids[-1] not in (200001, 200008)):
        raise RuntimeError(f"Unexpected generation length in {name}")
    if "chat" in name and text[1].strip() != "42":
        raise RuntimeError(f"Unexpected chat answer in {name}: {text[1][:100]!r}")
    if "ring" in name and int(prefill[1]) <= 8192:
        raise RuntimeError("Long prompt did not cross two ring boundaries")
    if "ring" in name and text[1].strip() != "949":
        raise RuntimeError(f"Unexpected last record in {name}: {text[1][:100]!r}")
    if lookup and "lookup=" + str(lookup) not in decode[0]:
        raise RuntimeError("Lookup was not active")
    if name == "code_lookup" and not re.search(r"accept=\d+/[1-9]", decode[0]):
        raise RuntimeError("No multi-row verification observed")
    print(prefill[0], decode[0], flush=True)
    return {"prompt_tokens": int(prefill[1]), "ids": ids, "prefill": prefill[0], "decode": decode[0],
            "sha256": hashlib.sha256(tokens[1].encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build/b70_engine")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lookup-abba", action="store_true", help="Run the 12-process lookup comparison instead")
    parser.add_argument("--depth", type=int, choices=range(1, 8), default=4, help="Lookup depth for the ABBA test")
    parser.add_argument("--tokens", type=int, default=128, help="Maximum generated tokens per ABBA process")
    args = parser.parse_args()
    report = {"card": args.card, "model": args.model.name, "cases": {}}
    with args.engine.open("rb") as f:
        report["engine_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    if args.lookup_abba:
        if not 1 <= args.tokens <= 8192:
            parser.error("--tokens must be in 1..8192")
        report.update(prompts=PROMPTS, cases=[])
        baseline = {}
        for arm, k in [("A1", 0), ("B1", args.depth), ("B2", args.depth), ("A2", 0)]:
            for tag, prompt in PROMPTS.items():
                case = run(args, arm + "_" + tag, prompt, args.tokens, lookup=k)
                ids = case.pop("ids")
                case.update(arm=arm, lookup=k, prompt=tag, generated=len(ids),
                            exact=baseline.setdefault(tag, ids) == ids)
                report["cases"].append(case)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                if not case["exact"]:
                    raise RuntimeError(f"{arm} {tag} output changed")
        print("MUSE_ABBA_PASS")
        return
    cases = report["cases"]

    def test(name, prompt, count, **options):
        cases[name] = run(args, name, prompt, count, **options)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        return cases[name]["ids"]

    test("chat", "What is six times seven? Reply only with the two digits.", 256)
    long_text = "".join(f"Record {i}: the station is open.\n" for i in range(950))
    long_text += "Which station record is last? Give the number only."
    for name, prompt, count, options in [
        ("code", CODE, 256, {"lookup": 7}),
        ("sample", CODE, 64, {"lookup": 4, "sample": True}),
        ("ring", long_text, 64, {"poison": True}),
    ]:
        base = test(name, prompt, count, sample=options.get("sample", False))
        candidate = test(name + ("_poison" if name == "ring" else "_lookup"), prompt, count, **options)
        if base != candidate:
            first = next((i for i, pair in enumerate(zip(base, candidate)) if pair[0] != pair[1]),
                         min(len(base), len(candidate)))
            raise RuntimeError(f"{name} token mismatch at {first}")
        print(f"{name} matched {len(base)} token IDs", flush=True)
    print("MUSE_STAGE1_GPU_PASS")


if __name__ == "__main__":
    main()
