#!/usr/bin/env python3
"""Measure Glimmer DFlash-2 against the same Arcane target with no assistant.

Use a clean start per arm, an empty context per prompt, verified Q4_K,
FP16 KV and Lossless mode. The worker includes the first ID in prefill.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time

from arcane_probe import PROMPTS, Worker, check_health, check_idle, journal_cursor, sha_ids, tokenize
from muse_glimmer_probe import require_ready


def steps(text):
    results = []
    for m in re.finditer(r"^\[Muse\] DFlash-2 steps=(\d+) guessed=(\d+) kept=(\d+) prefix=([\d,]+)$", text, re.M):
        count, guessed, kept = map(int, m.groups()[:3])
        prefix = list(map(int, m[4].split(",")))
        if not (count > 0 and guessed > kept > 0 and len(prefix) == 7 and prefix == sorted(prefix, reverse=True)
                and count >= prefix[0] and kept == sum(prefix)):
            raise ValueError("Expected both verified and rejected predictions")
        results.append(dict(steps=count, drafted=guessed, accepted=kept, through=prefix))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build/b70_engine")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--spec", type=int, choices=range(1, 8), required=True)
    p.add_argument("--control-depth", type=int, choices=range(8), default=0)
    p.add_argument("--card", type=int, default=0)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 32 <= args.tokens <= 8192:
        p.error("Expected --tokens 32..8192")
    check_idle()
    cursor = journal_cursor()
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
    cmd = [args.engine, "--model", args.model, "--card", str(args.card), "--ctx", "12288",
           "--kv", "f16", "--mode", "lossless", "--lookup", "0", "--reasoning-effort", "low"]
    prompts = {k: tokenize(args.engine, args.model, s, env, effort="low") for k, s in PROMPTS.items()}
    baseline, runs = {}, []
    with args.engine.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(engine_sha256=digest, model=args.model.name, draft=args.draft.name, card=args.card,
                  prompts=PROMPTS, started_utc=time.strftime("%FT%TZ", time.gmtime()), tokens=args.tokens,
                  input_sha256={k: sha_ids(v) for k, v in prompts.items()},
                  protocol="A B B A, fresh worker per arm. FP16 KV, ctx=12288, effort=low, greedy. "
                           "SHA-256 of comma-separated IDs. Summary triples give control, candidate, change (%).",
                  runs=runs)
    for arm in ("A1", "B1", "B2", "A2"):
        depth = args.spec if arm[0] == "B" else args.control_depth
        log = args.output / f"{arm}.log"
        print(time.strftime("%H:%M:%S"), arm, depth, "start", flush=True)
        with Worker(cmd + (["--draft", args.draft, "--spec", str(depth)] if depth else []), env, log, cursor) as w:
            require_ready(w.ready, 1, depth)
            if "[Muse] Q4_K decode: uniform (verified)" not in log.read_text():
                raise RuntimeError("Expected verified target kernel")
            run = dict(arm=arm, depth=depth, load_s=w.load_s, prompts={})
            runs.append(run)
            for tag, ids in prompts.items():
                row = run["prompts"][tag] = w.generate(ids, args.tokens)
                signature = (row["sha256"], row["n"], row["eos"])
                row["match"] = signature == baseline.setdefault(tag, signature)
                out.write_text(json.dumps(report, indent=2) + "\n")
                print(arm, tag, row["n"], row["prefill_tok_s"], row["decode_tok_s"], row["match"], flush=True)
                if not row["match"]:
                    raise RuntimeError(f"Lossless mismatch on {arm} {tag}")
        if depth:
            stats = steps(log.read_text())
            if len(stats) != len(prompts):
                raise RuntimeError(f"Wrong number of DFlash-2 summaries in {log}")
            for row, spec in zip(run["prompts"].values(), stats):
                if (spec["steps"] + spec["accepted"] != row["n"] + int(row["eos"]) - 1 or
                        any(spec["through"][depth:]) or spec["drafted"] > depth * spec["steps"]):
                    raise RuntimeError(f"Verifier counters disagree with emitted IDs in {log}")
                row["spec"] = spec
            out.write_text(json.dumps(report, indent=2) + "\n")
    check_idle()
    check_health(cursor)
    report["new_gpu_faults"] = 0

    def pair(get):
        a, b = (statistics.mean(get(r) for r in runs if r["arm"][0] == group) for group in "AB")
        return [round(a, 3), round(b, 3), round(100 * (b / a - 1), 2)]

    totals = report["summary"] = {"load_s": pair(lambda r: r["load_s"])}
    for metric in ("prefill_tok_s", "decode_tok_s"):
        totals[metric] = {k: pair(lambda r: r["prompts"][k][metric]) for k in prompts}
        totals[metric]["mean"] = pair(lambda r: statistics.mean(p[metric] for p in r["prompts"].values()))
    decode, prefill = totals["decode_tok_s"], totals["prefill_tok_s"]
    report["speed_gate"] = (decode["mean"][2] > 10 and all(decode[k][2] >= 0 for k in prompts)
                            and prefill["mean"][2] >= -15)
    print(totals, flush=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("MUSE_DFLASH_ABBA_IDENTITY_PASS", "SPEED_PASS" if report["speed_gate"] else "SPEED_HOLD")


if __name__ == "__main__":
    main()
