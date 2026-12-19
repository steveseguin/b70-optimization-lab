#!/usr/bin/env python3
"""Compare verified Q4_K and generic prompt projection on identical uncached Glimmer requests."""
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
from muse_glimmer_probe import require_ready
from verify_muse_glimmer_dflash import steps

SOURCE = "90b8112e985daff7fee9be48911f2b2bad6fd8d8"
FILES = {512: "notes/2026-12-19-muse-glimmer-15-q4k.md",
         2048: "arcane/README.md", 4096: "README.md"}
REQUEST = ("\n\nEnd of excerpt. Write a detailed review for a developer who is new to this project. "
           "Explain how to start, what data could verify a change, and which errors to look for. "
           "Include concrete references to the text. Aim for 500 words.")


def inputs(engine, model, env):
    def chat(s):
        return tokenize(engine, model, s + REQUEST, env, effort="low")

    other = chat("Empty excerpt.")
    prompts = {}
    for n, name in FILES.items():
        raw = subprocess.check_output(["git", "show", f"{SOURCE}:{name}"], cwd=Path(__file__).resolve().parent)
        ids = chat(raw[:80000].decode(errors="ignore"))
        suffix = 0
        for a, b in zip(reversed(ids), reversed(other)):
            if a != b:
                break
            suffix += 1
        if not 32 <= suffix < n <= len(ids):
            raise ValueError((name, suffix, len(ids)))
        prompts[str(n)] = ids[:n - suffix] + ids[-suffix:]
    return prompts


def summarize(runs):
    def pair(fn):
        a, b = (statistics.mean(fn(r) for r in runs if r["arm"][0] == group) for group in "AB")
        return [round(a, 3), round(b, 3), round((b / a - 1) * 100, 2)]

    result = {"load_s": pair(lambda r: r["load_s"])}
    for key in ("prefill_tok_s", "decode_tok_s"):
        result[key] = {n: pair(lambda r: r["prompts"][n][key]) for n in runs[0]["prompts"]}
        result[key]["mean"] = pair(lambda r: statistics.mean(v[key] for v in r["prompts"].values()))
    result["prefill_time_s"] = pair(lambda r: sum(v["prefill_ms"] for v in r["prompts"].values()) / 1000)
    result["speed_gate"] = (result["prefill_tok_s"]["mean"][2] >= 5 and
                            min(result["prefill_tok_s"][str(n)][2] for n in FILES) > 0 and
                            result["decode_tok_s"]["mean"][2] >= -3)
    return result


def serial_reference(ref, report):
    """Require a complete, independently generated control before launching a candidate."""
    keys = {str(n) for n in FILES}
    if (ref["model"] != report["model"] or ref["engine_sha256"] != report["engine_sha256"]
            or ref["input_sha256"] != report["input_sha256"] or set(ref["input_sha256"]) != keys
            or ref["depth"] != 0 or ref["draft"] is not None or not ref["cards"].isdigit()
            or ref["new_gpu_faults"] != 0 or [r["arm"] for r in ref["runs"]] != ["A1", "B1", "B2", "A2"]):
        raise ValueError("Expected a healthy one-card serial run on this engine, model and all three prompts")
    baseline = {}
    for run in ref["runs"]:
        if set(run["prompts"]) != keys or run["uniform"] != run["arm"].startswith("B"):
            raise ValueError("Incomplete serial prefill comparison")
        for n, row in run["prompts"].items():
            if (row["match"] is not True or row["n"] != 128 or row["prompt_tokens"] != int(n)
                    or row["eos"] is not False or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                    or row["sha256"] != baseline.setdefault(n, row["sha256"])):
                raise ValueError(f"Missing or mismatched serial G128 output at P{n}")
    return baseline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build/b70_engine")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--draft", type=Path, help="Check DFlash-2 at depth three in both arms")
    p.add_argument("--card", type=int, default=0)
    p.add_argument("--tp", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Also require an independent full serial report")
    args = p.parse_args()
    check_idle()
    cursor = journal_cursor()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0",
               B70_XMX_PREFILL="1", B70_MUSE_UNIFORM_Q4K="1", B70_TP_P2P="1")
    prompts = inputs(args.engine, args.model, env)
    cards = ",".join(str(i) for i in range(args.card, args.card + args.tp))
    depth = 3 if args.draft else 0
    cmd = [args.engine, "--model", args.model, "--cards", cards, "--ctx", "12288", "--kv", "f16",
           "--mode", "lossless", "--reasoning-effort", "low", "--lookup", "0"]
    if args.draft:
        cmd += ["--draft", args.draft, "--spec", str(depth)]
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    with args.engine.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    runs, baseline = [], {}
    report = dict(engine_sha256=digest, cards=cards, model=args.model.name,
                  draft=args.draft.name if args.draft else None, depth=depth,
                  source=SOURCE, files=FILES, request=REQUEST, started_utc=time.strftime("%FT%TZ", time.gmtime()),
                  protocol="ABBA, fresh workers. Uncached FP16 KV, ctx 12288, Lossless, low effort. "
                           "Greedy G128. Summary triples give A, B and percent change. "
                           "Digest of comma-separated output IDs including any stop.",
                  input_sha256={k: sha_ids(v) for k, v in prompts.items()}, runs=runs)
    if args.reference:
        ref = json.loads(args.reference.read_text())
        baseline = serial_reference(ref, report)
        report["serial_reference"] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    for arm in ("A1", "B1", "B2", "A2"):
        uniform = arm.startswith("B")
        log = args.output / (arm + ".log")
        run = dict(arm=arm, uniform=uniform, prompts={})
        runs.append(run)
        print(time.strftime("%H:%M:%S"), arm, "cards", cards, "depth", depth, flush=True)
        with Worker(cmd, dict(env, B70_MUSE_UNIFORM_PREFILL=str(int(uniform))), log, cursor) as w:
            require_ready(w.ready, args.tp, depth)
            text = log.read_text()
            path = "uniform (verified)" if uniform else "generic"
            if (f"[Muse] Q4_K prefill: {path}" not in text or "[Muse] Q4_K decode: uniform (verified)" not in text
                    or (args.tp > 1 and f"[TP] FP32 gather ranks={args.tp} via P2P " not in text)):
                raise RuntimeError(f"Unexpected path in {log}")
            run["load_s"] = w.load_s
            for n, ids in prompts.items():
                row = run["prompts"][n] = w.generate(ids, 128)
                if not args.reference and arm == "A1":
                    baseline[n] = row["sha256"]
                row["match"] = row["sha256"] == baseline[n]
                print(arm, n, row["prefill_tok_s"], row["decode_tok_s"], row["match"], flush=True)
                out.write_text(json.dumps(report, indent=2) + "\n")
                if not row["match"] or row["n"] != 128 or row["eos"]:
                    raise RuntimeError(f"Output mismatch or incomplete G128 at {arm} P{n}")
        if depth:
            stats = steps(log.read_text())
            for v, s in zip(run["prompts"].values(), stats, strict=True):
                if s["accepted"] + s["steps"] != 127 or any(s["through"][depth:]):
                    raise ValueError(f"Unexpected verifier stats {s}")
                v["spec"] = s
    check_idle()
    check_health(cursor)
    report.update(new_gpu_faults=0, summary=summarize(runs))
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"], flush=True)
    print("MUSE_PREFILL_IDENTITY_PASS", "SPEED_PASS" if report["summary"]["speed_gate"] else "SPEED_HOLD")


if __name__ == "__main__":
    main()
