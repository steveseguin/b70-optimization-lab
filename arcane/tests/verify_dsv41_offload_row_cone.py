#!/usr/bin/env python3
"""Opt-in Lossless 1214 prompt and following decode comparisons on streamed EP2 and EP4.

A warm expert slot survives resetting the prompt. Start a new worker for every arm
and keep prompt order identical. Only measure DSpark against the same DSpark setup.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time

from arcane_probe import Worker, check_health, check_idle, journal_cursor, sha_ids
from verify_dsv41_cold_cache import CONFIGS, MODELS, inspect_log
from verify_dsv41_row_cone import FILES, SAMPLE, SOURCE, inputs

# Order also determines the cold expert state seen by each prompt. No shared prefixes are restored.
REQUESTS = (2048, 4096, 639, 640, 3053)
SKIPS = {"full": 0, "chunk": 39936, "fixed": 90624, "row": 95488}
ARMS = ("full", "serialA", "serialB", "A1", "B1", "B2", "A2")


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(path)


def summary(runs, controls):
    def pair(fn):
        a, b = (statistics.mean(fn(r) for r in runs if r["arm"][0] == k) for k in "AB")
        return [round(a, 3), round(b, 3), round((b / a - 1) * 100, 2)]

    result = {k: pair(lambda r: r[k]) for k in ("load_s", "direct_mib", "promotions")}
    for key in ("prefill_tok_s", "decode_tok_s"):
        result[key] = {str(n): pair(lambda r: r["prompts"][str(n)][key]) for n in REQUESTS}
        result[key]["mean"] = pair(lambda r: statistics.mean(v[key] for v in r["prompts"].values()))
    result["end_to_end_seconds"] = pair(lambda r: sum(
        p["prefill_ms"] + p["decode_ms"] for p in r["prompts"].values()) / 1000)
    # Total throughput for exactly the same set of queries and token counts. Excludes load.
    result["throughput_change_pct"] = round(100 * (result["end_to_end_seconds"][0] /
                                                   result["end_to_end_seconds"][1] - 1), 2)
    # A fixed tail alone changes P4096. It leaves every P2048 chunk untouched.
    tail_only = controls == ["row", "fixed"]
    result["speed_gate"] = (result["prefill_tok_s"]["2048"][2] >= (-3 if tail_only else 5)
                            and result["prefill_tok_s"]["4096"][2] >= 5
                            and result["decode_tok_s"]["mean"][2] >= -3 and result["throughput_change_pct"] >= 5)
    return result


def restore_check(args, cmd, draft, env, ids, baseline, cursor, nr):
    """Check a partial compressor state in a separate process. No speed score."""
    log = args.output / "restore.log"
    flags = dict(B70_DSV41_CAUSAL_CONE_PREFILL="1", B70_DSV41_ROW_CONE_PREFILL="1",
                 B70_DSV41_OFFLOAD_ROW_CONE="1", B70_DSV41_CONE_RAMP256=str(int(args.candidate == "row")),
                 B70_HOST_CACHE="1", B70_HOST_CACHE_MIN="128", B70_HOST_CACHE_MB="32", B70_DSV41_HC_PROFILE="1")
    print(time.strftime("%H:%M:%S"), args.config, "check prefix restore", flush=True)
    with Worker(cmd + ["--draft", draft, "--spec", "5"], dict(env, **flags), log, cursor) as w:
        if not {"spec=dspark", "mtp=5", "mode=lossless", "kv=f16", f"tp={nr}"}.issubset(w.ready.split()):
            raise RuntimeError(w.ready)
        for count, expect in ((641, 0), (2048, 641)):
            w.command("R")
            fed = w.command("F " + " ".join(map(str, ids[:count])), "@@FED ", timeout=660)
            fields = dict(s.split("=", 1) for s in fed.split()[4:] if "=" in s)
            if (int(fed.split()[1]) != count or int(fields["restored"]) != expect
                    or int(fields["eval"]) != count - expect):
                raise RuntimeError(f"Wrong restored prefix: {fed}")
        p = w.generate_after_feed(int(fed.split()[2]), 128)
        if (p["n"], p["eos"], p["sha256"]) != baseline:
            raise RuntimeError("Restored output differs from full serial")
    inspect_log(log, nr)
    text = log.read_text()
    if "hc_restore pos=641 " not in text or "5632 block rows" not in text:
        raise RuntimeError("Missing partial-prefix restore or row bound")
    return dict(evaluated=1407, restored=641, skipped_rows=5632, match=True, n=p["n"],
                sha256=p["sha256"], eos=p["eos"], flags=flags)


def run(args):
    check_idle()
    cursor = journal_cursor()
    quant, nr = CONFIGS[args.config]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
    model, = (args.models / MODELS[quant]).glob("*-00001-of-*.gguf")
    draft = args.models / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
    ple = args.models / "engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
    cards = ",".join(map(str, range(nr)))
    cmd = [args.engine, "--model", model, "--ple", ple, "--cards", cards, "--ctx", "8192",
           "--kv", "f16", "--mode", "lossless", "--xeh", "off", "--embed-host", "--moe-host-gb", "auto"]
    prompts = inputs(args.engine, model, env)
    reference = None
    if args.resident:
        if quant != "iq2":
            raise ValueError("Only compare identical quantizations")
        reference = json.loads(args.resident.read_text())
        if (reference["model"] != model.name or reference["ple"] != ple.name or reference["sample"] != SAMPLE
                or any(reference["input_sha256"][str(n)] != sha_ids(prompts[n]) for n in REQUESTS)):
            raise ValueError("Resident reference uses a different model, prompt or sampler")
        if "comparisons" in reference:
            reference = reference["comparisons"]["live"]
        if reference["new_gpu_faults"] or reference["runs"][0]["policy"] != "full":
            raise ValueError("Expected a full, healthy resident reference")
        reference = reference["runs"][0]["prompts"]
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    with args.engine.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    controls = [args.control, args.candidate]
    baseline, placements, runs = {}, {}, []
    report = dict(engine_sha256=digest, config=args.config, model=model.name, draft=draft.name, ple=ple.name, cards=cards,
                  started_utc=time.strftime("%FT%TZ", time.gmtime()), source_revision=SOURCE, controls=controls,
                  prompts={n: FILES[n] for n in REQUESTS}, input_sha256={n: sha_ids(prompts[n]) for n in REQUESTS},
                  sample=SAMPLE, runs=runs, resident_reference=reference is not None,
                  protocol="Lossless FP16 KV, ctx 8192, no expert profile, no host prompt cache. Fresh full serial, "
                           "two serial controls, then fresh DSpark k=5 ABBA. G128 except G64 seeded P3053. "
                           "Digest includes stops. Totals cover every request. Summary is A, B, change (%).")
    for arm in ARMS:
        dspark = arm[0] in "AB"
        index = int(arm[0] == "B" or arm == "serialB")
        policy = "full" if arm == "full" else controls[index]
        flags = dict(B70_DSV41_CAUSAL_CONE_PREFILL=str(int(policy != "full")),
                     B70_DSV41_ROW_CONE_PREFILL="1",
                     B70_DSV41_OFFLOAD_ROW_CONE=str(int(policy in ("row", "fixed"))),
                     B70_DSV41_CONE_RAMP256=str(int(policy not in ("full", "fixed"))))
        extra = ["--draft", draft, "--spec", "5"] if dspark else []
        log = args.output / (arm + ".log")
        print(time.strftime("%H:%M:%S"), args.config, arm, policy, flush=True)
        with Worker(cmd + extra, dict(env, **flags), log, cursor) as w:
            expected = {f"tp={nr}", "kv=f16", "mode=lossless", "mtp=5" if dspark else "mtp=0",
                        "spec=dspark" if dspark else "spec=none"}
            if not expected.issubset(w.ready.split()):
                raise RuntimeError(w.ready)
            text = log.read_text()
            if "path=epn embed_host=1 offload=1" not in text or "prefill_chunk=512 " not in text:
                raise RuntimeError(f"Expected EP-N cold offload and 512 token prompts in {log}")
            run = dict(arm=arm, policy=policy, flags=flags, load_s=w.load_s, prompts={})
            runs.append(run)
            for n in REQUESTS:
                if n == 3053:
                    w.command("R")
                    w.command(SAMPLE)
                p = run["prompts"][str(n)] = w.generate(prompts[n], 64 if n == 3053 else 128, prefill_timeout=660)
                sig = (p["n"], p["eos"], p["sha256"])
                p["match"] = sig == baseline.setdefault(n, sig)
                if reference:
                    q = reference["sample" if n == 3053 else str(n)]
                    p["match"] &= sig == (q["n"], q["eos"], q["sha256"])
                save(out, report)
                print(time.strftime("%H:%M:%S"), arm, n, p["prefill_tok_s"], p["decode_tok_s"], p["match"], flush=True)
                if not p["match"]:
                    raise RuntimeError(f"Lossless mismatch at {arm} P{n}")
        run.update(inspect_log(log, nr, dspark=dspark))
        if run["placement"] != placements.setdefault(dspark, run["placement"]):
            raise RuntimeError(f"Cold expert placement changed unexpectedly at {arm}")
        text = log.read_text()
        match = re.search(r"causal_cone_pf skipped (\d+) block passes, (\d+) block rows", text)
        run["skipped_rows"] = int(match[2]) if match else 0
        if run["skipped_rows"] != SKIPS[policy]:
            raise RuntimeError(f"Incorrect policy in {log}: {run['skipped_rows']} vs {SKIPS[policy]}")
        promoted = re.findall(r"(\d+) promotions", text)
        if len(promoted) != nr:
            raise RuntimeError(f"Incomplete promotion counters in {log}")
        run["promotions"] = sum(map(int, promoted))
        if dspark:
            stats = re.search(r"spec dspark\(k=5\): (\d+) verify steps, (\d+) drafted, (\d+) accepted", text)
            if not stats or not (int(stats[1]) > 0 and int(stats[2]) > int(stats[3]) > 0):
                raise RuntimeError(f"Expected DSpark accept and rollback in {log}")
            run["dspark"] = dict(zip(("steps", "drafted", "accepted"), map(int, stats.groups())))
        save(out, report)
    report["summary"] = summary(runs, controls)
    save(out, report)
    if args.restore:
        report["restore"] = restore_check(args, cmd, draft, env, prompts[2048], baseline[2048], cursor, nr)
    check_idle()
    check_health(cursor)
    report["new_gpu_faults"] = 0
    save(out, report)
    print(report["summary"])
    print("OFFLOAD_CONE_IDENTITY_PASS", "SPEED_PASS" if report["summary"]["speed_gate"] else "SPEED_HOLD")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", choices=CONFIGS, required=True)
    p.add_argument("--resident", type=Path, help="Optional six-card IQ2 full serial receipt")
    p.add_argument("--restore", action="store_true", help="Also check output after a 641-token prefix restore")
    p.add_argument("--control", choices=["chunk", "row"], default="chunk")
    p.add_argument("--candidate", choices=["row", "fixed"], default="fixed")
    args = p.parse_args()
    if args.control == args.candidate:
        p.error("Choose different control and candidate schedules")
    run(args)
