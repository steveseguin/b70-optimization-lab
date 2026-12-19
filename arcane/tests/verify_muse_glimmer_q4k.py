#!/usr/bin/env python3
"""Hardware ABBA check for the Muse Glimmer 1.5 uniform Q4_K verifier.

Every prompt starts at position zero. Each fresh worker runs the serial target,
then lookup at depth two. Report hashes only, including EOS if emitted.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from arcane_probe import PROMPTS, Worker, check_health, check_idle, journal_cursor, sha_ids, tokenize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build/b70_engine")
    p.add_argument("--card", type=int, default=0)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--output", type=Path, required=True, help="New directory for the report and logs")
    args = p.parse_args()
    if not 2 <= args.tokens <= 8192:
        p.error("Expected --tokens 2..8192")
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
    report = dict(engine_sha256=digest, model=args.model.name, card=args.card, prompts=PROMPTS,
                  started_utc=time.strftime("%FT%TZ", time.gmtime()), tokens=args.tokens,
                  input_sha256={k: sha_ids(v) for k, v in prompts.items()},
                  protocol="Fresh process per arm, FP16 KV, ctx=12288, effort=low, greedy. Serial then lookup2. "
                           "SHA-256 of comma-separated IDs. Summary triples: generic, uniform, relative change (%).",
                  runs=runs)
    for arm in ("A1", "B1", "B2", "A2"):
        candidate = arm.startswith("B")
        log = args.output / f"{arm}.log"
        print(time.strftime("%H:%M:%S"), arm, "start", flush=True)
        with Worker(cmd, dict(env, B70_MUSE_UNIFORM_Q4K=str(int(candidate))), log, cursor) as w:
            if not all(f in w.ready for f in ("arch=muse-glimmer ", "tp=1 ", "spec=none ", "mode=lossless")):
                raise RuntimeError(w.ready)
            path = "uniform (verified)" if candidate else "generic"
            if "[Muse] Q4_K decode: " + path not in log.read_text():
                raise RuntimeError(f"Missing {path} dispatch in {log}")
            run = dict(arm=arm, kernel=path, load_s=w.load_s, stages={})
            runs.append(run)
            for mode, depth in (("serial", 0), ("lookup2", 2)):
                if depth:
                    w.command("R")
                    w.command(f"O lookup {depth}")
                rows = run["stages"][mode] = {}
                for tag, ids in prompts.items():
                    r = rows[tag] = w.generate(ids, args.tokens)
                    r["match"] = r["sha256"] == baseline.setdefault(tag, r["sha256"])
                    out.write_text(json.dumps(report, indent=2) + "\n")
                    print(arm, mode, tag, r["n"], r["decode_tok_s"], r["match"], flush=True)
                    if not r["match"]:
                        raise RuntimeError(f"Lossless ID mismatch on {arm} {mode} {tag}")
    check_idle()
    check_health(cursor)
    report["new_gpu_faults"] = 0

    def pair(get):
        a, b = (statistics.mean(get(r) for r in runs if r["arm"][0] == group) for group in "AB")
        return [round(a, 3), round(b, 3), round(100 * (b / a - 1), 2)]

    totals = report["summary"] = {"load_s": pair(lambda r: r["load_s"])}
    for mode in ("serial", "lookup2"):
        totals[mode] = {}
        for metric in ("prefill_tok_s", "decode_tok_s"):
            totals[mode][metric] = {
                k: pair(lambda r: r["stages"][mode][k][metric]) for k in prompts
            }
            totals[mode][metric]["mean"] = pair(
                lambda r: statistics.mean(p[metric] for p in r["stages"][mode].values()))
    print(totals, flush=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("MUSE_Q4K_ABBA_PASS")


if __name__ == "__main__":
    main()
