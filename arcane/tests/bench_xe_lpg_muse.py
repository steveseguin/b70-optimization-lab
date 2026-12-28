"""Fresh-process Xe-LPG Muse diagnostics.

Use --arms control candidate candidate control for a paired run. A candidate-only
run needs --reference <control-directory>/runs.jsonl to establish parity. Version
2 saves the control workload and tokenized prompts in plan.json. Only references
with that exact control engine, model, flags and workload qualify. Candidate
binaries, drafts and flags may differ and are recorded separately. Keep the
whole directory. trials.jsonl is provisional, runs.jsonl contains final results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from arcane_probe import tokenize

SCHEMA = "arcane.xe-lpg-muse.v2"
EFFORT = "low"
OPTIONS = ["--card", "0", "--ctx", "512", "--slots", "1", "--mode", "lossless", "--kv", "f16", "--temp", "0"]

PROMPTS = {
    "arithmetic": "What is 9 times 7? Answer with just the number.",
    "code": "Write a one-line Python function named square that returns its argument squared. Output only code.",
    "prose": "In a single short sentence, explain why a rainbow appears after rain.",
    "copy": "Repeat exactly, without commentary: A cedar and a maple stood beside the lake. A cedar and a maple stood beside the lake.",
}


def parse(text, key):
    match = re.search(r"^" + key + r"\s+(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\)(.*)$", text, re.M)
    if not match:
        raise ValueError(f"Missing {key} statistics")
    n, ms, rate, extra = match.groups()
    return dict(tokens=int(n), ms=float(ms), tps=float(rate), details=extra.strip())


def flags(args, arm):
    overrides = args.control_set if arm == "control" else args.set
    return dict(B70_PROMPT_LOOKUP="0", B70_MUSE_UNIFORM_Q4K="1",
                **dict(item.split("=", 1) for item in overrides))


def environment(args, arm):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("B70_")}
    env.update(flags(args, arm))
    return env


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make_plan(args):
    candidate = args.candidate or args.engine
    fingerprints = {path: sha(path) for path in {args.engine, args.model, candidate}}
    control = dict(modelSha256=fingerprints[args.model], engineSha256=fingerprints[args.engine],
                   flags=flags(args, "control"), options=OPTIONS, limit=args.limit, template="--chat", effort=EFFORT)
    trial = dict(engineSha256=fingerprints[candidate], flags=flags(args, "candidate"),
                 draftSha256=sha(args.draft) if any(a.startswith("draft") for a in args.arms) else None)
    prompts = {}
    for case in args.cases:
        ids = tokenize(args.engine, args.model, PROMPTS[case], environment(args, "control"), EFFORT)
        if not ids or len(ids) + args.limit > 512:
            raise ValueError(f"Invalid prompt length for {case}")
        if candidate != args.engine or trial["flags"] != control["flags"]:
            if ids != tokenize(candidate, args.model, PROMPTS[case], environment(args, "candidate"), EFFORT):
                raise ValueError(f"Candidate prompt IDs differ for {case}")
        prompts[case] = dict(text=PROMPTS[case], ids=ids)
    return dict(schema=SCHEMA, control=control, candidate=trial, prompts=prompts, arms=args.arms)


def valid(row, plan):
    ids = row["tokens"]
    return (isinstance(ids, list) and 0 < len(ids) <= plan["control"]["limit"]
            and all(type(i) is int and 0 <= i < 202048 for i in ids)
            and len(ids) == row["decode"]["tokens"]
            and len(plan["prompts"][row["case"]]["ids"]) == row["prefill"]["tokens"]
            and row["answer"].strip() and (row["case"] != "arithmetic" or row["answer"] == "63"))


def prior_controls(path, plan):
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(path)
    prior_path = path.with_name("plan.json")
    prior = json.loads(prior_path.read_bytes())
    if prior.get("schema") != SCHEMA or prior["control"] != plan["control"]:
        raise ValueError("Reference control identity or workload differs")
    if any(prior["prompts"].get(k) != v for k, v in plan["prompts"].items()):
        raise ValueError("Reference prompt or token IDs differ")
    if "control" not in prior["arms"]:
        raise ValueError("Reference lacks control coverage")
    identity = sha(prior_path)
    refs = {}
    seen = []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        case = row["case"]
        seen.append((row["arm"], case))
        if (row["planSha256"] != identity or row["parity"] not in ("control", "match")
                or row["matches"] is False or row["repeatable"] is False or not valid(row, prior)):
            raise ValueError("Invalid prior trial")
        if row["arm"] == "control":
            if case in refs and refs[case] != row["tokens"]:
                raise ValueError("Conflicting reference IDs")
            refs[case] = row["tokens"]
    if (seen != [(arm, c) for arm in prior["arms"] for c in prior["prompts"]]
            or not set(plan["prompts"]).issubset(refs)):
        raise ValueError("Incomplete reference control coverage")
    if any(r["tokens"] != refs[r["case"]] for r in rows):
        raise ValueError("Conflicting reference IDs")
    plan["reference"] = dict(planSha256=identity, runsSha256=sha(path))
    return refs


def qualify(rows, refs):
    """Resolve candidates after all controls, even when the candidate ran first."""
    for row in rows:
        case, arm = row["case"], row["arm"]
        repeats = [r["tokens"] for r in rows if r["case"] == case and r["arm"] == arm and r is not row]
        row["repeatable"] = all(t == row["tokens"] for t in repeats) if repeats else None
        controls = [r["tokens"] for r in rows if r["case"] == case and r["arm"] == "control"]
        if case in refs:
            controls.append(refs[case])
        if arm == "control" and case not in refs:
            row.update(matches=None, parity="control")
        elif not controls:
            row.update(matches=None, parity="unavailable")
        else:
            match = all(t == row["tokens"] for t in controls)
            row.update(matches=match, parity="match" if match else "mismatch")


def sample(exe, args, case, arm, index):
    import psutil
    name = f"{index:02d}-{case}-{arm}"
    path = args.output / (name + ".log")
    cmd = [str(exe), "--model", str(args.model), *OPTIONS, "--chat", PROMPTS[case],
           "--reasoning-effort", EFFORT, "--gen", str(args.limit)]
    env = environment(args, arm)
    if arm.startswith("draft"):
        cmd += ["--draft", str(args.draft), "--spec", arm[-1]]
    elif arm.startswith("lookup"):
        cmd += ["--lookup", arm[-1]]
    available = psutil.virtual_memory().available
    with path.open("xb") as stream:
        t0 = time.monotonic()
        process = psutil.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        rss = 0
        while process.poll() is None:
            try:
                memory = process.memory_info()
                rss = max(rss, getattr(memory, "peak_wset", memory.rss))
                available = min(available, psutil.virtual_memory().available)
            except psutil.NoSuchProcess:
                break
            time.sleep(0.1)
        rc = process.wait()
        wall = time.monotonic() - t0
    if rc:
        raise RuntimeError(f"{name} failed, return code {rc}. See {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    pre = parse(text, "PREFILL")
    dec = parse(text, "DECODE")
    if "mode=lossless" not in dec["details"] or "kv=f16" not in dec["details"] or pre["details"]:
        raise RuntimeError(f"Wrong quality, KV or restored prefix in {name}")
    if arm.startswith("draft") and f"dflash2={arm[-1]}" not in dec["details"]:
        raise RuntimeError(f"No DFlash-2 in {name}")
    if arm.startswith("lookup") and f"lookup={arm[-1]}" not in dec["details"]:
        raise RuntimeError(f"No lookup in {name}")
    if arm in ("control", "candidate") and any(key in dec["details"] for key in ("dflash2=", "lookup=")):
        raise RuntimeError(f"Unexpected speculative decoding in {name}")
    token_lines = re.findall(r"^TOKENS ([\d,]+)$", text, re.M)
    if len(token_lines) != 1:
        raise RuntimeError(f"Missing or ambiguous output IDs in {name}")
    tokens = list(map(int, token_lines[0].split(",")))
    if dec["tokens"] != len(tokens):
        raise RuntimeError(f"Token count mismatch in {name}")
    answer = text.split("\nTEXT ", 1)[1].strip()
    load = re.search(r"VRAM=([\d.]+) GiB \| ([\d.]+)s", text)
    return dict(name=name, case=case, arm=arm, tokens=tokens, answer=answer,
                load_s=float(load[2]), device_GiB=float(load[1]), peak_process_rss=rss,
                minimum_available_ram=available, wall_s=round(wall, 3), prefill=pre, decode=dec,
                first_token_after_load_ms=pre["ms"], inference_ms=round(pre["ms"] + dec["ms"], 2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--candidate", type=Path)
    cli.add_argument("--draft", type=Path)
    cli.add_argument("--reference", type=Path, help="prior v2 runs.jsonl beside plan.json, including control trials")
    cli.add_argument("--cases", nargs="+", choices=PROMPTS, default=["arithmetic", "code", "prose"])
    cli.add_argument("--arms", nargs="+", default=["control", "candidate", "candidate", "control"],
                     choices=["control", "candidate", "lookup2", "draft1", "draft2", "draft3"])
    cli.add_argument("--limit", type=int, default=192)
    cli.add_argument("--set", action="append", default=[], help="candidate B70_ flag, NAME=VALUE")
    cli.add_argument("--control-set", action="append", default=[])
    args = cli.parse_args()
    if not all(re.fullmatch(r"B70_[A-Z0-9_]+=\S+", item) and
               item.split("=", 1)[0] not in ("B70_PROMPT_LOOKUP", "B70_MUSE_UNIFORM_Q4K")
               for item in args.set + args.control_set):
        cli.error("Only B70_ flags allowed. Prompt lookup and uniform weight validation are set by the harness.")
    if not 1 <= args.limit <= 256 or any(a.startswith("draft") for a in args.arms) and not args.draft:
        cli.error("Expected 1..256 tokens and --draft for DFlash-2")
    if len(set(args.cases)) != len(args.cases):
        cli.error("Specify each case once. Repeat arms to test repeatability.")
    plan = make_plan(args)
    refs = prior_controls(args.reference, plan)
    args.output.mkdir(parents=True, exist_ok=False)
    plan_path = args.output / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    identity = sha(plan_path)
    rows = []
    with (args.output / "trials.jsonl").open("x", encoding="utf-8") as out:
        for i, arm in enumerate(args.arms):
            for case in args.cases:
                exe = args.engine if arm == "control" else (args.candidate or args.engine)
                row = sample(exe, args, case, arm, i)
                row.update(planSha256=identity, matches=None, parity="pending")
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)
                print(row["name"], row["prefill"]["tps"], row["decode"]["tps"],
                      row["decode"]["details"], row["wall_s"], row["answer"][:160], flush=True)
                if not valid(row, plan):
                    raise RuntimeError(f"Wrong token count or incomplete answer in {row['name']}")
    qualify(rows, refs)
    with (args.output / "runs.jsonl").open("x", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row), file=out)
            print(row["name"], "parity", row["parity"], "repeatable", row["repeatable"])
    if any(r["matches"] is False or r["repeatable"] is False for r in rows):
        raise RuntimeError("Control or repeated output differs. Inspect runs.jsonl.")


if __name__ == "__main__":
    main()
