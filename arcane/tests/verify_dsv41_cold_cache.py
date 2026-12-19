#!/usr/bin/env python3
"""Opt-in DeepSeek-V4.1-Flash-1214 cold offload ABBA comparison on idle B70s.

Run in the Arcane environment, with --models pointing at the Unsloth GGUF directory.
Every process starts without an expert profile or prompt cache. Stage 1 is Lossless.
The optional second stage is Balanced after a reset and mode switch. Report separately.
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

ARMS = [("A1", False), ("B1", True), ("B2", True), ("A2", False)]
MODELS = {"iq2": "UD-IQ2_XXS", "q3": "UD-Q3_K_XL"}
CONFIGS = {"iq2_4": ("iq2", 4), "iq2_2": ("iq2", 2), "q3_4": ("q3", 4)}
PLACEMENT = re.compile(r"offload rank (\d+): tier0 (\d+) experts.*?tier1 (\d+) experts.*?"
                       r"tier2 (\d+) experts streamed.*?probation (\d+) per block")
READS = re.compile(r"offload rank (\d+): hits (\d+) resident .*? (\d+) staged .*? (\d+) experts staged.*?"
                   r"tier2 direct (\d+) \(([\d.]+) MiB\) buffered (\d+) fallbacks (\d+)")


def inspect_log(path, nr, *, dspark=True):
    text = path.read_text(errors="replace")
    placement = {int(m[1]): dict(zip(("permanent", "host", "streamed", "cache_per_layer"),
                                     map(int, m.groups()[1:]))) for m in PLACEMENT.finditer(text)}
    reads = {int(m[1]): dict(zip(("resident_hits", "staged_hits", "staged_experts", "direct_reads",
                                  "direct_mib", "buffered", "fallbacks"),
                                 [float(x) if "." in x else int(x) for x in m.groups()[1:]]))
             for m in READS.finditer(text)}
    if set(placement) != set(range(nr)) or set(reads) != set(placement) or "explicit none (cold order)" not in text:
        raise RuntimeError(f"Missing rank counters or warm profile in {path}")
    if any(r["buffered"] or r["fallbacks"] for r in reads.values()):
        raise RuntimeError(f"Direct IO fallback in {path}")
    if not any(r["direct_reads"] and r["direct_mib"] > 0 for r in reads.values()):
        raise RuntimeError(f"Missing direct reads in {path}")
    expected = "spec=dspark(k=5)" if dspark else "spec=none"
    if "kv=f16 row_invariant=1" not in text or expected not in text:
        raise RuntimeError(f"Unexpected inference configuration in {path}")
    return dict(placement=[placement[i] for i in range(nr)], reads=[reads[i] for i in range(nr)],
                direct_mib=round(sum(r["direct_mib"] for r in reads.values()), 1))


def summary(runs):
    def pair(get):
        a, b = (statistics.mean(get(r) for r in runs if r["arm"][0] == group) for group in "AB")
        return [round(a, 3), round(b, 3), round(100.0 * (b / a - 1), 2) if a else None]
    result = {k: pair(lambda r: r[k]) for k in ("load_s", "direct_mib")}
    for mode in runs[0]["modes"]:
        result[mode] = {}
        for metric in ("decode_tok_s", "prefill_tok_s"):
            result[mode][metric] = {
                tag: pair(lambda r: r["modes"][mode][tag][metric]) for tag in PROMPTS
            }
            result[mode][metric]["mean"] = pair(
                lambda r: statistics.mean(p[metric] for p in r["modes"][mode].values()))
    return result


def run_config(args, label, env, out, report, cursor):
    quant, nr = CONFIGS[label]
    model, = (args.models / MODELS[quant]).glob("*-00001-of-*.gguf")
    draft = args.models / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
    ple = args.models / "engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
    for path in (args.engine, model, draft, ple):
        if not path.is_file():
            raise FileNotFoundError(path)
    cards = ",".join(map(str, range(nr)))
    cmd = [args.engine, "--model", model, "--ple", ple, "--draft", draft, "--spec", "5", "--cards", cards,
           "--ctx", "8192", "--kv", "f16", "--mode", "lossless", "--xeh", "off", "--embed-host",
           "--moe-host-gb", "auto"]
    prompts = {tag: tokenize(args.engine, model, prompt, env) for tag, prompt in PROMPTS.items()}
    runs = []
    config = report["configs"][label] = dict(model=model.name, draft=draft.name, ple=ple.name, cards=cards,
                                            input_sha256={k: sha_ids(v) for k, v in prompts.items()}, runs=runs)
    baseline = {}
    stages = [("lossless", args.tokens)]
    if args.balanced:
        stages.append(("balanced", args.balanced))
    for arm, candidate in ARMS:
        flags = dict(B70_DSV41_PROBATION_SLACK=str(int(candidate)), B70_DSV41_COLD_LRU=str(int(candidate)))
        log = args.output / f"{label}_{arm}.log"
        print(time.strftime("%H:%M:%S"), label, arm, "start", flush=True)
        with Worker(cmd, dict(env, **flags), log, cursor) as w:
            if f"tp={nr} " not in w.ready or "mode=lossless" not in w.ready or "spec=dspark" not in w.ready:
                raise RuntimeError(w.ready)
            run = dict(arm=arm, flags=flags, load_s=w.load_s, modes={})
            runs.append(run)
            for mode, count in stages:
                if mode == "balanced":
                    w.command("R")
                    w.command("O mode 1")
                rows = run["modes"][mode] = {}
                for tag, ids in prompts.items():
                    result = rows[tag] = w.generate(ids, count)
                    key = (mode, tag)
                    result["match"] = result["sha256"] == baseline.setdefault(key, result["sha256"])
                    out.write_text(json.dumps(report, indent=2) + "\n")
                    print(label, arm, mode, tag, result["n"], result["decode_tok_s"], result["match"], flush=True)
                    if mode == "lossless" and not result["match"]:
                        raise RuntimeError(f"Lossless mismatch: {label} {arm} {tag}")
        run.update(inspect_log(log, nr))
        print(label, arm, "load", run["load_s"], "p", [p["cache_per_layer"] for p in run["placement"]],
              "direct MiB", run["direct_mib"], flush=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    if runs[0]["placement"] == runs[1]["placement"]:
        raise RuntimeError(f"Cache policy did not change for {label}")
    config["summary"] = summary(runs)
    print(label, "summary", config["summary"], flush=True)
    out.write_text(json.dumps(report, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build/b70_engine")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New directory for JSON and per-process logs")
    p.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--balanced", type=int, default=64, help="After switching from Lossless (0 to skip)")
    args = p.parse_args()
    if not (1 <= args.tokens <= 4096 and 0 <= args.balanced <= 4096):
        p.error("Invalid output lengths")
    check_idle()
    cursor = journal_cursor()
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    env = {key: val for key, val in os.environ.items() if not key.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
    with args.engine.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(engine_sha256=sha, started_utc=time.strftime("%FT%TZ", time.gmtime()), prompts=PROMPTS,
                  protocol="Fresh process per arm, no xeh, no prompt cache, FP16 KV, DSpark k=5, ctx=8192. "
                           "Means weight each prompt equally. Summary triples are control, candidate, percent change. "
                           "Direct reads cover loading plus all stages. SHA-256 over comma-separated decimal IDs, "
                           "including EOS if present.",
                  configs={})
    for label in args.configs:
        run_config(args, label, env, out, report, cursor)
    check_idle()
    check_health(cursor)
    report["new_gpu_faults"] = 0
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("COLD_CACHE_PASS")


if __name__ == "__main__":
    main()
