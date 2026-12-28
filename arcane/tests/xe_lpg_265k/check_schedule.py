"""Exercise private Xe-LPG Qwen4 scheduling with native CPU and worker references."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from build_schedule import CHECK, TESTS
from check_xe_lpg_images import QWEN4_CHAT

ROOT = Path(__file__).parent
LENGTHS = (7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257)


def verify_worker(exe):
    report = json.loads(exe.with_name("images.json").read_bytes())
    if (
        hashlib.sha256(exe.read_bytes()).hexdigest() != report["exe_sha256"]
        or report["device"] != "arl-s"
        or report["list_only"]
        or report["failures"]
        or report["required"] != list(QWEN4_CHAT) + CHECK
        or report["compiled"] != len(report["selected"])
        or report["compiled"] < 59
        or any(i["matrix"] or i["returncode"] for i in report["selected"])
    ):
        raise ValueError("Expected offline Xe-LPG audit of all five additional images")


def replay(exe, model, enabled, layout, prefixes=False):
    ref = json.loads((TESTS / "xe_lpg_qwen4_reference.json").read_bytes())
    cases = ref["cases"] + ref["chats"]
    tokens = json.loads((ROOT / "inputs.json").read_bytes())["long"]
    requests = []
    for case in cases:
        requests += [
            "R",
            "F " + " ".join(map(str, case["input"])),
            "G2 " + str(len(case["output"])),
        ]
    for index, length in enumerate(LENGTHS):
        # Distinct prefixes prevent a prior case from masking a tail.
        ids = tokens[:length]
        ids[0] = 1000 + index
        requests += ["R", "F " + " ".join(map(str, ids)), "G2 4"]
    if prefixes:
        row = json.loads((TESTS / "xe_lpg_qwen4_sparse.json").read_bytes())
        requests.append("R")
        start = 0
        for length, _ in row["checkpoints"]:
            requests.append("F " + " ".join(map(str, row["input"][start:length])))
            start = length
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
    if enabled:
        env.update(B70_XE_LPG_QWEN4_FULL="1", B70_XE_LPG_QWEN4_SORTED=str(layout))
    cmd = [
        exe,
        "--model",
        model,
        "--card",
        "0",
        "--ctx",
        "32768",
        "--kv",
        "f16",
        "--temp",
        "0",
        "--serve",
    ]
    run = subprocess.run(
        cmd,
        input="\n".join(requests + ["Q"]) + "\n",
        env=env,
        capture_output=True,
        check=True,
        text=True,
        timeout=420 if prefixes else 240,
    )
    lines = run.stdout
    if (
        "@@ERR" in lines
        or not lines.rstrip().endswith("@@BYE")
        or "spec=none" not in lines
    ):
        raise ValueError("Worker failed to complete lossless replay")
    parts = lines.split("@@DONE")[:-1]
    outputs = [
        list(map(int, re.findall(r"^@@(?:TOK|EOS) (\d+)$", part, re.M)))
        for part in parts
    ]
    if len(parts) != len(cases) + len(LENGTHS):
        raise ValueError("Incomplete schedule test")
    for case, actual in zip(cases, outputs):
        if actual != case["output"]:
            raise ValueError(case["name"] + " changed")
    for n, part in zip(LENGTHS, parts[len(cases) :], strict=True):
        if not re.search(
            r"^@@FED " + str(n) + r" .*restored=0 eval=" + str(n) + r"\b", part, re.M
        ):
            raise ValueError(f"Expected {n} fresh tokens")
    if any(not result for result in outputs):
        raise ValueError("Empty output")
    if prefixes:
        feeds = re.findall(
            r"^@@FED (\d+) (\d+) [\d.]+ restored=0 eval=(\d+) restore_ms=[\d.]+$",
            lines.rsplit("@@DONE", 1)[1],
            re.M,
        )
        previous = 0
        differences = []
        predictions = []
        for (n, cpu), fields in zip(row["checkpoints"], feeds, strict=True):
            count, prediction, evaluated = map(int, fields)
            if (count, evaluated) != (n - previous,) * 2:
                raise ValueError(f"Invalid incremental feed at {n}")
            if prediction != cpu:
                differences.append((n, cpu, prediction))
            predictions.append(prediction)
            previous = n
        print(
            len(predictions), "prefix checks. CPU differences", differences, flush=True
        )
        # This is a paired regression test. Keep the independent CPU fixture unchanged.
        if differences and differences != [(2042, 18, 248044)]:
            raise ValueError("Unexpected CPU discrepancy")
        outputs.append(predictions)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--sorted", type=int, choices=(0, 1, 2, 3), default=3)
    parser.add_argument(
        "--check-prefixes",
        action="store_true",
        help="Compare 29 incremental predictions through 2176 tokens. Report the known CPU difference.",
    )
    args = parser.parse_args()
    exe = args.engine.resolve(strict=True)
    verify_worker(exe)
    control = replay(exe, args.model, False, 0, args.check_prefixes)
    print(
        "Control passed, checking full tiles with sorted layout",
        args.sorted,
        flush=True,
    )
    candidate = replay(exe, args.model, True, args.sorted, args.check_prefixes)
    if candidate != control:
        raise ValueError("Schedule changed greedy IDs")
    print(
        "PASS pinned oracle and fresh input lengths",
        *LENGTHS,
        "total IDs",
        sum(map(len, candidate)),
    )
