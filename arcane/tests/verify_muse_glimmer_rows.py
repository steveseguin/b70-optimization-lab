#!/usr/bin/env python3
"""Opt-in FP32 snapshots and same-image verification for Glimmer's three prompts.

Build the two standalone C++ tests in this directory first. Pass --check-only
to rescore an existing local run without opening a GPU or reading weights.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import numpy as np

from arcane_probe import PROMPTS, check_health, check_idle, journal_cursor, sha_ids, tokenize

POSITIONS = [0, 69, 122, 123, 129, 162, 166, 218, 255]
BOUNDARIES = [0, 61, 125, 189, 253, 509, 1021, 2045, 4093, 6140, 8189]


def score(prefix, boundaries):
    n, m, *ids = map(int, prefix.with_suffix(".input").read_text().split())
    log = prefix.with_suffix(".log").read_text()
    if n + m != len(ids) or m != 256 or not 1 <= n <= 256 or "MUSE_ROWS_PASS" not in log or "MUSE_GPU_OK" not in log:
        raise ValueError(f"Incomplete probe for {prefix}")
    cases = [(int(w), int(k)) for w, k in re.findall(r"ROWS M=(\d+) exact_logits=(\d+)", log)]
    bounds = {int(pos): int(k) for pos, k in re.findall(r"BOUNDARY pos=(\d+) exact_logits=(\d+)", log)}
    if cases != [(w, 202048 * m) for w in range(1, 9)] or bounds != {p: 35 * 202048 for p in boundaries}:
        raise ValueError(f"Unexpected width or boundary coverage in {prefix}")

    def snapshot(suffix):
        a = np.fromfile(prefix.with_suffix(suffix), "<f4").astype("f8").reshape(53, len(POSITIONS), 6656)
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite snapshot {prefix}{suffix}")
        return a

    def norm(a):
        return np.sqrt(np.sum(a * a, axis=-1))

    a, b = snapshot(".cpu.bin"), snapshot(".bin")
    cosine = np.sum(a * b, axis=-1) / norm(a) / norm(b)
    relative = norm(a - b) / norm(a)
    cpu = [s.split() for s in prefix.with_suffix(".cpu.txt").read_text().splitlines() if s.startswith("REFERENCE ")]
    if len(cpu) != m or any(int(row[1]) != i or int(row[3]) != ids[n + i] for i, row in enumerate(cpu)):
        raise ValueError(f"CPU and GPU have different forced sequences in {prefix}")
    differences = [dict(index=int(i), rank=int(r), gap=float(g))
                   for _, i, best, actual, r, g, _ in cpu if best != actual]
    comparisons = dict(positions=POSITIONS, minimum_cosine=round(float(cosine.min()), 10),
                       maximum_relative_l2=round(float(relative.max()), 9),
                       final_relative_l2=[round(float(x), 8) for x in relative[-1]],
                       final_cosine=[round(float(x), 10) for x in cosine[-1]],
                       min_cosine_per_layer=[round(float(x), 10) for x in cosine.min(axis=1)],
                       cpu_top_two_margin=[float(cpu[i][-1]) for i in POSITIONS])
    return dict(prompt_tokens=n, prompt_ids_sha256=sha_ids(ids[:n]), tokens=m, generated_ids_sha256=sha_ids(ids[n:]),
                reference_top1=m - len(differences), disagreements=differences, activation_comparison=comparisons,
                projection_outputs=int(re.search(r"exact_outputs=(\d+)", log)[1]),
                widths=dict(cases), boundary_positions=bounds)


def run(args):
    check_idle()
    cursor = journal_cursor()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0",
               B70_MUSE_UNIFORM_Q4K="1", B70_VERIFY_CHUNK="8")
    args.output.mkdir(parents=True)
    for tag, text in PROMPTS.items():
        prefix = args.output / tag
        ids = tokenize(args.engine, args.model, text, env, effort="low")
        prompt = prefix.with_suffix(".prompt")
        prompt.write_text(f"{len(ids)} 256 " + " ".join(map(str, ids)) + "\n")
        cmd = [args.probe, args.model, str(args.card), prefix]
        if tag == "code":
            cmd.append("--boundaries")
        check_idle()
        check_health(cursor)
        print("Probe", tag, flush=True)
        with prompt.open("rb") as src, prefix.with_suffix(".log").open("xb") as log:
            p = subprocess.Popen(cmd, stdin=src, stdout=log, stderr=subprocess.STDOUT, env=env)
            deadline = time.monotonic() + 900
            try:
                while p.poll() is None:
                    try:
                        p.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        check_health(cursor)
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"Probe timed out for {tag}")
            finally:
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
                    p.wait(timeout=60)
            check_health(cursor)
            check_idle()
            if p.returncode:
                raise RuntimeError(f"GPU probe exited {p.returncode}, see {log.name}")
            log.write(b"MUSE_GPU_OK faults=0\n")
    for tag in PROMPTS:
        prefix = args.output / tag
        print("CPU", tag, flush=True)
        with prefix.with_suffix(".input").open("rb") as src, prefix.with_suffix(".cpu.txt").open("xb") as log:
            subprocess.run([args.oracle, args.model, prefix.with_suffix(".cpu.bin")],
                           env=env, stdin=src, stdout=log, check=True, timeout=900)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build/b70_engine")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only:
        if not all((args.model, args.probe, args.oracle)):
            parser.error("Supply --model, --probe and --oracle to run the checks")
        run(args)
    results = {tag: score(args.output / tag, BOUNDARIES if tag == "code" else []) for tag in PROMPTS}
    (args.output / "comparisons.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if any(v["disagreements"] for v in results.values()):
        raise SystemExit("Independent top-1 mismatch, see comparisons.json")
    print("MUSE_ROWS_REFERENCE_PASS")
