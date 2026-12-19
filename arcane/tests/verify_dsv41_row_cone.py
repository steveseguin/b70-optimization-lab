#!/usr/bin/env python3
"""Opt-in six-card DeepSeek-V4.1-Flash-1214 Lossless prefill comparison, IQ2_XXS, FP16 KV.

Score a serial full-network reference before the regular chunk policy and
the proposed schedule. Never compare timings to the no-draft reference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from arcane_probe import Worker, check_health, check_idle, journal_cursor, sha_ids, tokenize

SOURCE = "1ce62400d979126911583f37f19c3193d5d77438"
FILES = {2048: "notes/2026-12-12-deepseek41-6xb70-blueprint.md",
         4096: "README.md", 8192: "arcane/README.md",
         639: "arcane/include/runtime/deepseek41_speed_cone.hpp",
         640: "arcane/include/runtime/dispatch_m.hpp",
         2541: "docs/host-stability-and-fault-diagnosis.md",
         3053: "arcane/include/runtime/dsv41_expert_tier.hpp"}
MAIN = (2048, 4096, 8192)
# Each of these two schedules has one P3053 greedy request and another seeded one.
# Count every skipped (token, block) pair, including both P3053 requests.
SKIPPED = {"full": 0, "chunk": 144896, "row": 274432, "fixed": 264704}
END = ("\n\nEnd of excerpt. Write a self-contained technical review of this excerpt for a new contributor. "
       "Explain what they can implement immediately, which measurements would be appropriate, and how "
       "they could detect and recover from a failure. Refer to concrete details. Allow about 500 words.")
SAMPLE = "S temp=0.7 top_p=0.92 top_k=32 rep=1.05 rep_n=64 seed=1214"


def inputs(engine, model, env):
    def chat(text):
        return tokenize(engine, model, text + END, env)

    other = chat("No source.")
    result = {}
    for n, name in FILES.items():
        raw = subprocess.check_output(["git", "show", f"{SOURCE}:{name}"], cwd=Path(__file__).resolve().parents[2])
        ids = chat(raw[:80000].decode(errors="ignore"))
        suffix = 0
        for a, b in zip(reversed(ids), reversed(other)):
            if a != b:
                break
            suffix += 1
        if not 32 <= suffix < n <= len(ids):
            raise ValueError((name, len(ids), suffix))
        result[n] = ids[:n - suffix] + ids[-suffix:]
    return result


def run(args):
    check_idle()
    cursor = journal_cursor()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
    model, = (args.models / "UD-IQ2_XXS").glob("*-00001-of-*.gguf")
    draft = args.models / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
    ple = args.models / "engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
    cmd = [args.engine, "--model", model, "--ple", ple, "--cards", "0,1,2,3,4,5", "--ctx", "12288",
           "--kv", "f16", "--mode", "lossless", "--xeh", "off"]
    prompts = inputs(args.engine, model, env)
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    with args.engine.open("rb") as f:
        engine_sha = hashlib.file_digest(f, "sha256").hexdigest()
    baseline, runs = {}, []
    report = dict(engine_sha256=engine_sha, model=model.name, ple=ple.name, draft=draft.name, sources=FILES,
                  source_revision=SOURCE, started_utc=time.strftime("%FT%TZ", time.gmtime()), runs=runs,
                  input_sha256={n: sha_ids(t) for n, t in prompts.items()}, sample=SAMPLE,
                  protocol="Full serial with fixed width 512, then ABBA with DSpark k=5. IQ2_XXS, f16 KV, "
                           "six GPUs. No reuse. G128 for greedy tests, G64 seeded.",
                  controls=["row", "fixed"] if args.fixed else ["chunk", "row"])
    for arm in ("full", "A1", "B1", "B2", "A2"):
        ref = arm == "full"
        candidate = arm.startswith("B")
        policy = "full" if ref else report["controls"][int(candidate)]
        flags = dict(B70_DSV41_CAUSAL_CONE_PREFILL=str(int(not ref)),
                     B70_DSV41_ROW_CONE_PREFILL=str(int(policy in ("row", "fixed"))),
                     B70_DSV41_CONE_RAMP256=str(int(policy != "fixed")))
        command = cmd if ref else cmd + ["--draft", draft, "--spec", "5"]
        log = args.output / (arm + ".log")
        print(time.strftime("%H:%M:%S"), arm, flush=True)
        with Worker(command, dict(env, **flags), log, cursor) as w:
            run = dict(arm=arm, policy=policy, flags=flags, load_s=w.load_s, prompts={})
            runs.append(run)
            if not all(s in w.ready for s in ("tp=6 ", "mode=lossless", "mtp=0 " if ref else "mtp=5 ",
                                               "spec=none " if ref else "spec=dspark ")):
                raise RuntimeError(w.ready)
            if "path=ep6 embed_host=0 offload=0" not in log.read_text():
                raise RuntimeError("Expected six-card resident path")
            for n in list(prompts) + ["sample"]:
                if n == "sample":
                    w.command("R")
                    w.command(SAMPLE)
                ids = prompts[3053 if n == "sample" else n]
                r = run["prompts"][str(n)] = w.generate(ids, 64 if n == "sample" else 128)
                signature = (r["sha256"], r["n"], r["eos"])
                r["match"] = signature == baseline.setdefault(n, signature)
                out.write_text(json.dumps(report, indent=2) + "\n")
                print(time.strftime("%H:%M:%S"), arm, n, r["prefill_tok_s"], r["n"], r["match"], flush=True)
                if not r["match"]:
                    raise RuntimeError(f"Lossless mismatch in {arm} P{n}")
        text = log.read_text()
        match = re.search(r"causal_cone_pf skipped (\d+) block passes, (\d+) block rows", text)
        run["skipped_rows"] = int(match[2]) if match else 0
        if ("kv=f16 row_invariant=1" not in text or "prefill_chunk=512 " not in text
                or ref != (match is None) or run["skipped_rows"] != SKIPPED[policy]):
            raise RuntimeError(f"Unexpected prefill policy in {log}")
        if not ref:
            stats = re.search(r"spec dspark\(k=5\): (\d+) verify steps, (\d+) drafted, (\d+) accepted", text)
            if not stats or not (int(stats[1]) > 0 and int(stats[2]) > int(stats[3]) > 0):
                raise RuntimeError(f"Expected DSpark accept and rollback in {log}")
            run["dspark"] = dict(zip(("steps", "drafted", "accepted"), map(int, stats.groups())))
        out.write_text(json.dumps(report, indent=2) + "\n")
    check_idle()
    check_health(cursor)
    report["new_gpu_faults"] = 0
    totals = report["prefill_tok_s"] = {}
    for n in MAIN:
        a, b = (statistics.mean(r["prompts"][str(n)]["prefill_tok_s"] for r in runs if r["arm"].startswith(g))
                for g in "AB")
        totals[n] = dict(prior=round(a, 3), candidate=round(b, 3), percent=round(100 * (b / a - 1), 2))
    gains = [v["percent"] for v in totals.values()]
    report["speed_gate"] = (gains[1] > 5 and gains[2] > 5 and gains[0] >= -3 if args.fixed
                            else sum(v >= 5 for v in gains) >= 2 and min(gains) >= -3)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(totals)
    print("ROW_CONE_IDENTITY_PASS", "SPEED_PASS" if report["speed_gate"] else "SPEED_HOLD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed", action="store_true", help="Compare the row policy with and without the 256 tail")
    run(parser.parse_args())
