#!/usr/bin/env python3
"""Uncached output checks with long generations, stop IDs, ring wraps and seeded sampling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from arcane_probe import PROMPTS, Worker, check_health, check_idle, journal_cursor, sha_ids, tokenize

EXTRA = {
    "sql": ("A table tracks flight legs using airport, origin, destination, arrival_utc, departure_utc, and trip_id. "
            "Write a PostgreSQL query that flags missed connections within an itinerary. Include sample data and "
            "discuss ties."),
    "french": ("Expliquez en français comment une équipe de bénévoles pourrait organiser une bibliothèque itinérante "
               "en milieu rural. Donnez un exemple d’itinéraire et proposez un moyen de mesurer son impact après six mois."),
    "reasoning": ("A museum has 11 rooms, each connected by doors to exactly four other rooms. Two rooms share at most "
                  "one door. Must there be a pair of rooms linked by two different paths of length two? Give a proof or "
                  "a counterexample."),
}
RING = ("".join(f"Record {i}: the station is open.\n" for i in range(950)) +
        "Which station record is last? Give the number only.")
SAMPLE = "S temp=0.7 top_k=32 top_p=0.92 seed=531"
CASES = {
    "chat": ("What is six times seven? Reply only with the two digits.", 256, 1, None),
    "code": (PROMPTS["code"], 256, 7, None),
    "ring": (RING, 64, 2, None),
    **{k: (v, 512, 2, None) for k, v in EXTRA.items()},
    "sample": (PROMPTS["code"], 64, 4, SAMPLE),
    "penalty": (EXTRA["french"], 96, 3, SAMPLE + " rep=1.08 rep_n=64"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build/b70_engine")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--card", type=int, default=0)
    args = p.parse_args()
    check_idle()
    cursor = journal_cursor()
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
    cmd = [args.engine, "--model", args.model, "--card", str(args.card), "--ctx", "12288",
           "--kv", "f16", "--mode", "lossless", "--lookup", "0", "--reasoning-effort", "low"]
    prompts = {k: tokenize(args.engine, args.model, c[0], env, effort="low") for k, c in CASES.items()}
    if len(prompts["ring"]) <= 8192:
        raise RuntimeError("Expected two wraps of the sliding ring")
    with args.engine.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(engine_sha256=digest, model=args.model.name, card=args.card, holdout=EXTRA,
                  started_utc=time.strftime("%FT%TZ", time.gmtime()), runs=[],
                  input_sha256={k: sha_ids(v) for k, v in prompts.items()},
                  protocol="Two fresh processes. Lossless, FP16 KV, ctx 12288, low effort. "
                           "All IDs include EOS if emitted. SHA-256 of comma-separated IDs. Identity only.")
    baseline = {}
    for arm in ("generic-serial", "uniform-lookup"):
        opt = arm != "generic-serial"
        flags = dict(B70_MUSE_UNIFORM_Q4K=str(int(opt)), B70_GEMMA4_SWA_RING_POISON_OLD="nan" if opt else "off")
        log = args.output / f"{arm}.log"
        print(time.strftime("%H:%M:%S"), arm, "start", flush=True)
        with Worker(cmd, dict(env, **flags), log, cursor) as w:
            if not all(f in w.ready for f in ("arch=muse-glimmer ", "tp=1 ", "spec=none ", "mode=lossless")):
                raise RuntimeError(w.ready)
            path = "uniform (verified)" if opt else "generic"
            if "[Muse] Q4_K decode: " + path not in log.read_text():
                raise RuntimeError(f"Missing {path} dispatch in {log}")
            run = dict(arm=arm, flags=flags, cases={})
            report["runs"].append(run)
            for tag, (_, cap, lookup, params) in CASES.items():
                w.command("R")
                if opt:
                    w.command(f"O lookup {lookup}")
                if params:
                    w.command(params)
                result = run["cases"][tag] = w.generate(prompts[tag], cap)
                result.update(sample=params, lookup=lookup if opt else 0,
                              match=result["sha256"] == baseline.setdefault(tag, result["sha256"]))
                out.write_text(json.dumps(report, indent=2) + "\n")
                print(time.strftime("%H:%M:%S"), arm, tag, result["n"], result["eos"], result["match"], flush=True)
                if not result["match"] or (tag in ("chat", "ring") and not result["eos"]):
                    raise RuntimeError(f"Output mismatch or missing EOS on {arm} {tag}")
    check_health(cursor)
    check_idle()
    report["new_gpu_faults"] = 0
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("MUSE_HOLDOUT_PASS")


if __name__ == "__main__":
    main()
