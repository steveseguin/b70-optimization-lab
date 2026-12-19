#!/usr/bin/env python3
"""Run a diagnostic Glimmer DFlash-2 depth sweep against the serial rows test."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

from arcane_probe import PROMPTS, journal_cursor
from muse_glimmer_probe import probe_env, run_probe, serial_ids


def score(path, operators):
    text = path.read_text()
    if not all(x in text for x in ("MUSE_DF2_PASS", "MUSE_GPU_OK faults=0", "Q4_K=uniform (verified)")):
        raise ValueError(f"Incomplete probe in {path}")
    if operators and "DF2_OPERATORS_PASS conv=106496 selector_widths=7" not in text:
        raise ValueError(f"Missing operator checks in {path}")
    result = {}
    pattern = r"DF2_DEPTH k=(\d+) steps=(\d+) kept=(\d+) guessed=(\d+) seconds=([\d.]+) prefix=([0-9,]+)"
    for row in re.finditer(pattern, text):
        k, steps, kept, drafted = map(int, row.groups()[:4])
        seconds = float(row[5])
        prefix = list(map(int, row[6].split(",")))
        if not (k not in result and steps > 0 and steps + kept == 255 and kept == sum(prefix)
                and steps * k >= drafted > kept > 0 and len(prefix) == k and steps >= prefix[0]
                and prefix == sorted(prefix, reverse=True) and seconds > 0 and math.isfinite(seconds)):
            raise ValueError(f"Unexpected verifier counters in {path}")
        result[k] = dict(seconds=seconds, steps=steps, accepted=kept, drafted=drafted, prefix=prefix,
                         per_step=round(255 / steps, 5), observed_rate=round(255 / seconds, 4))
    if sorted(result) != list(range(1, 8)):
        raise ValueError(f"Incomplete depth sweep in {path}")
    return result


def run(args):
    if not args.check_only:
        cursor = journal_cursor()
        args.output.mkdir(parents=True)
    depths, oracle = {}, {}
    for tag in PROMPTS:
        source, oracle[tag] = serial_ids(args.rows, tag)
        log = args.output / f"{tag}.log"
        if not args.check_only:
            cmd = [args.probe, args.model, args.draft, str(args.card), args.output / f"{tag}.bin"]
            if tag == "code":
                cmd.append("--operators")
            print("Probe", tag, flush=True)
            run_probe(cmd, probe_env(), source, log, cursor)
        depths[tag] = score(log, tag == "code")
    means = {k: round(statistics.mean(v[k]["observed_rate"] for v in depths.values()), 5) for k in range(1, 8)}
    best = max(means, key=means.get)
    result = dict(internal_probe="Diagnostic only. One fresh process per prompt. Each depth starts with an empty KV "
                  "cache. Rate excludes prompt and first ID. Use 255/elapsed only for choosing a depth for ABBA.",
                  oracle_ids=oracle, probes=depths, means=means, choice=best, new_gpu_faults=0)
    (args.output / "sweep.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("MUSE_DFLASH_PROBE_PASS", best, means)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, required=True, help="Output from verify_muse_glimmer_rows.py")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--card", type=int, default=0)
    p.add_argument("--probe", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not args.check_only and not all((args.probe, args.draft, args.model)):
        p.error("Supply --probe, --draft and --model to run the sweep")
    run(args)
