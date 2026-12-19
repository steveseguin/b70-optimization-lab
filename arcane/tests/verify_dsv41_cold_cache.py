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


def draft_activity(text, *, scored=True):
    """Separate changes in draft work from changes to the amount of data cached."""
    policy, = re.findall(r"DSpark offload-aware p_min: Tier-0 share ([\d.]+) -> lossless ([\d.e+-]+) "
                         r"balanced ([\d.e+-]+) cum_p_min ([\d.e+-]+) min_nd (\d+) "
                         r"\(B70_DSV41_OFFLOAD_AUTO_PMIN=0 disables\)", text)
    data, = re.findall(r"spec dspark\(k=5\): (\d+) verify steps, (\d+) drafted, (\d+) accepted "
                       r".*?, (\d+) empty drafts \((\d+) reject\)", text)
    steps, drafted, accepted, empty, rejected = map(int, data)
    if rejected or not 0 < drafted <= 5 * steps or not 0 <= accepted <= drafted:
        raise ValueError("Invalid DSpark counters or nonfinite drafts")
    # A short restore or mode switch may have all proposals accepted or rejected.
    if scored and accepted in (0, drafted):
        raise ValueError("Expected DSpark acceptance and rollback during the speed comparison")
    thresholds = dict(lossless=float(policy[1]), balanced=float(policy[2]), cumulative=float(policy[3]),
                      min_nd=int(policy[4]))
    return dict(policy_share=float(policy[0]), dspark=dict(thresholds=thresholds, steps=steps,
                                                         drafted=drafted, accepted=accepted, empty=empty))


def check_split_reads(path, run, control, enabled):
    """Only the number of system calls may change. All rows and bytes must be accounted for."""
    counters = re.findall(r"offload rank (\d+): hits .*?direct_bytes=(\d+) quartered=(\d+)", path.read_text())
    if (len(counters) != len(run["reads"]) or len(counters) != len(control["reads"])
            or {int(x[0]) for x in counters} != set(range(len(counters)))
            or run["placement"] != control["placement"]):
        raise RuntimeError(f"Missing counters or changed expert placement in {path}")
    for rank, size, count in counters:
        r = run["reads"][int(rank)]
        r.update(direct_bytes=int(size), quartered=int(count))
        old = control["reads"][int(rank)]
        if (not r["direct_bytes"] or abs(r["direct_bytes"] / (1 << 20) - r["direct_mib"]) > 0.051
                or r["quartered"] > r["staged_experts"]
                or r["direct_reads"] != old["direct_reads"] + 9 * r["quartered"]
                or any(r[k] != old[k] for k in ("resident_hits", "staged_hits", "staged_experts", "direct_bytes"))):
            raise RuntimeError(f"Incorrect or changed expert stream at rank {rank} in {path}")
    if bool(sum(r["quartered"] for r in run["reads"])) != enabled:
        raise RuntimeError(f"Wrong single-miss path in {path}")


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
    serial = [args.engine, "--model", model, "--ple", ple, "--cards", cards,
           "--ctx", "8192", "--kv", "f16", "--mode", "lossless", "--xeh", "off", "--embed-host",
           "--moe-host-gb", "auto"]
    cmd = serial + ["--draft", draft, "--spec", "5"]
    prompts = {tag: tokenize(args.engine, model, prompt, env) for tag, prompt in PROMPTS.items()}
    runs = []
    config = report["configs"][label] = dict(model=model.name, draft=draft.name, ple=ple.name, cards=cards,
                                            input_sha256={k: sha_ids(v) for k, v in prompts.items()}, runs=runs)
    baseline = {}
    if args.split_single:
        log = args.output / f"{label}_serial.log"
        print(time.strftime("%H:%M:%S"), label, "all-layer serial reference", flush=True)
        flags = dict(B70_DSV41_CAUSAL_CONE_PREFILL="0", B70_DSV41_TIER2_SPLIT_SINGLE="0")
        with Worker(serial, dict(env, **flags), log, cursor) as w:
            if not {f"tp={nr}", "mode=lossless", "spec=none", "mtp=0", "kv=f16"}.issubset(w.ready.split()):
                raise RuntimeError(w.ready)
            ref = config["serial"] = dict(flags=flags, prompts={})
            for tag, ids in prompts.items():
                p = ref["prompts"][tag] = w.generate(ids, args.tokens)
                baseline["lossless", tag] = (p["n"], p["eos"], p["sha256"])
        ref.update(inspect_log(log, nr, dspark=False))
        if "causal_cone_pf skipped " in log.read_text():
            raise RuntimeError(f"Unexpected skipped work in {log}")
        out.write_text(json.dumps(report, indent=2) + "\n")
    stages = [("lossless", args.tokens)]
    if args.balanced:
        stages.append(("balanced", args.balanced))
    for arm, candidate in ARMS:
        flags = dict(B70_DSV41_PROBATION_SLACK=str(int(candidate)), B70_DSV41_COLD_LRU=str(int(candidate)))
        if args.split_single:
            flags = dict(B70_DSV41_TIER2_SPLIT_SINGLE=str(int(candidate)), B70_DSV41_TIER2_SLICE_PAR="1",
                         B70_DSV41_TIER2_DIRECT="1")
        log = args.output / f"{label}_{arm}.log"
        print(time.strftime("%H:%M:%S"), label, arm, "start", flush=True)
        with Worker(cmd, dict(env, **flags), log, cursor) as w:
            if not {f"tp={nr}", "mode=lossless", "spec=dspark", "mtp=5", "kv=f16"}.issubset(w.ready.split()):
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
                    signature = (result["n"], result["eos"], result["sha256"])
                    result["match"] = signature == baseline.setdefault(key, signature)
                    out.write_text(json.dumps(report, indent=2) + "\n")
                    print(label, arm, mode, tag, result["n"], result["decode_tok_s"], result["match"], flush=True)
                    if (mode == "lossless" or args.split_single) and not result["match"]:
                        raise RuntimeError(f"{mode} mismatch: {label} {arm} {tag}")
        run.update(inspect_log(log, nr))
        if args.split_single:
            check_split_reads(log, run, runs[0], candidate)
            run.update(draft_activity(log.read_text()))
            if run["dspark"] != runs[0]["dspark"] or run["policy_share"] != runs[0]["policy_share"]:
                raise RuntimeError(f"Different DSpark activity in {log}")
        print(label, arm, "load", run["load_s"], "p", [p["cache_per_layer"] for p in run["placement"]],
              "direct MiB", run["direct_mib"], flush=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    if not args.split_single and runs[0]["placement"] == runs[1]["placement"]:
        raise RuntimeError(f"Cache policy did not change for {label}")
    config["summary"] = summary(runs)
    if args.split_single:
        scores = config["summary"]["lossless"]
        config["speed_gate"] = (scores["decode_tok_s"]["mean"][2] >= 5 and
                                scores["prefill_tok_s"]["mean"][2] >= -3)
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
    p.add_argument("--split-single", action="store_true", help="Test quarter reads with unchanged cache capacity")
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
    if args.split_single:
        report["policy"] = "Whole vs four aligned reads per matrix on a single Tier-2 miss"
    for label in args.configs:
        run_config(args, label, env, out, report, cursor)
    check_idle()
    check_health(cursor)
    report["new_gpu_faults"] = 0
    out.write_text(json.dumps(report, indent=2) + "\n")
    if args.split_single:
        print("SINGLE_MISS_IDENTITY_PASS", {k: "SPEED_PASS" if r["speed_gate"] else "SPEED_HOLD"
                                            for k, r in report["configs"].items()})
    else:
        print("COLD_CACHE_PASS")


if __name__ == "__main__":
    main()
