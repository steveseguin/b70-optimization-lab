#!/usr/bin/env python3
"""Uncached output checks with long generations, stop IDs, ring wraps and seeded sampling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from arcane_probe import PROMPTS, Worker, check_health, check_idle, journal_cursor, sha_ids, tokenize
from muse_glimmer_probe import require_ready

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
    p.add_argument("--card", type=int, default=0, help="Index of first card in a contiguous group")
    p.add_argument("--tp", type=int, choices=(1, 2, 4), default=1, help="Candidate card count")
    p.add_argument("--host", action="store_true", help="Require host staging for every multi-card arm")
    p.add_argument("--draft", type=Path, help="Test this DFlash-2 companion instead of prompt lookup")
    p.add_argument("--spec", type=int, choices=range(1, 8))
    p.add_argument("--scalar-verify", action="store_true", help="Force one-row dispatch in the candidate")
    p.add_argument("--edges", action="store_true", help="Also cross the 6143 ring shift and fill the final KV slots")
    args = p.parse_args()
    if args.spec and not args.draft:
        p.error("--spec needs --draft")
    check_idle()
    cursor = journal_cursor()
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
    cmd = [args.engine, "--model", args.model, "--ctx", "12288",
           "--kv", "f16", "--mode", "lossless", "--lookup", "0", "--reasoning-effort", "low"]
    prompts = {k: tokenize(args.engine, args.model, c[0], env, effort="low") for k, c in CASES.items()}
    if len(prompts["ring"]) <= 8192:
        raise RuntimeError("Expected two wraps of the sliding ring")
    cases = dict(CASES)
    if args.edges:
        # These are deliberately constructed correctness inputs. Never include their timings in a benchmark.
        prefix, suffix = prompts["ring"] * 2, prompts["code"][1:]
        for key, pos, count, params in (
                ("shift", 6143, 64, "S temp=1.2 top_k=128 top_p=0.99 rep=1.15 rep_n=2 seed=1943"),
                ("last2", 12286, 3, SAMPLE + " rep=1.1 rep_n=1"),
                ("last1", 12287, 2, "S reset")):
            prompts[key] = prefix[:pos - len(suffix)] + suffix
            if len(prompts[key]) != pos:
                raise RuntimeError("Unexpected edge fixture geometry")
            cases[key] = (None, count, 7, params)
    with args.engine.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(engine_sha256=digest, model=args.model.name, card=args.card, holdout=EXTRA,
                  started_utc=time.strftime("%FT%TZ", time.gmtime()), runs=[],
                  input_sha256={k: sha_ids(v) for k, v in prompts.items()},
                  protocol="Two fresh processes. Lossless, FP16 KV, ctx 12288, low effort. "
                           "All IDs include EOS if emitted. SHA-256 of comma-separated IDs. Identity only.")
    baseline = {}
    for arm in ("generic-serial", "uniform-dflash" if args.draft else "uniform-lookup"):
        opt = arm != "generic-serial"
        learned = opt and args.draft is not None
        extra = ["--draft", args.draft] if learned else []
        if learned and args.spec:
            extra += ["--spec", str(args.spec)]
        flags = dict(B70_MUSE_UNIFORM_Q4K=str(int(opt)), B70_GEMMA4_SWA_RING_POISON_OLD="nan" if opt else "off")
        if opt and args.scalar_verify:
            flags["B70_VERIFY_CHUNK"] = "1"
        tp = args.tp if opt else 1
        cards = ",".join(str(i) for i in range(args.card, args.card + tp))
        flags["B70_TP_P2P"] = "0" if args.host else "1"
        log = args.output / f"{arm}.log"
        print(time.strftime("%H:%M:%S"), arm, "start", flush=True)
        with Worker(cmd + ["--cards", cards] + extra, dict(env, **flags), log, cursor) as w:
            depth = (args.spec or 3) if learned else 0
            require_ready(w.ready, tp, depth)
            path = "uniform (verified)" if opt else "generic"
            if "[Muse] Q4_K decode: " + path not in log.read_text():
                raise RuntimeError(f"Missing {path} dispatch in {log}")
            if "[Muse] Q4_K prefill: " + path not in log.read_text():
                raise RuntimeError(f"Missing {path} prompt dispatch in {log}")
            transport = "host" if args.host else "P2P"
            if tp > 1 and f"[TP] FP32 gather ranks={tp} via {transport} " not in log.read_text():
                raise RuntimeError(f"Unexpected TP transport in {log}")
            run = dict(arm=arm, flags=flags, cards=cards, cases={})
            if learned:
                run.update(draft=args.draft.name, spec=depth)
            report["runs"].append(run)
            for tag, (_, cap, lookup, params) in cases.items():
                w.command("R")
                if opt and not learned:
                    w.command(f"O lookup {lookup}")
                if params:
                    w.command(params)
                result = run["cases"][tag] = w.generate(prompts[tag], cap)
                signature = (result["sha256"], result["n"], result["eos"])
                result.update(sample=params, lookup=lookup if opt and not learned else 0,
                              match=signature == baseline.setdefault(tag, signature))
                out.write_text(json.dumps(report, indent=2) + "\n")
                print(time.strftime("%H:%M:%S"), arm, tag, result["n"], result["eos"], result["match"], flush=True)
                if not result["match"] or (tag in ("chat", "ring") and not result["eos"]):
                    raise RuntimeError(f"Output mismatch or missing EOS on {arm} {tag}")
                if tag in ("last1", "last2", "shift") and result["n"] != cap:
                    raise RuntimeError(f"Incomplete boundary coverage on {arm} {tag}")
    check_health(cursor)
    check_idle()
    report["new_gpu_faults"] = 0
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("MUSE_HOLDOUT_PASS")


if __name__ == "__main__":
    main()
