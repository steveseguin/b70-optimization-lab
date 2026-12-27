"""Fresh-process Xe-LPG Muse diagnostics. Keep tokens, visible replies and raw logs for each trial."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import psutil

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


def sample(exe, args, case, arm, index):
    name = f"{index:02d}-{case}-{arm}"
    path = args.output / (name + ".log")
    cmd = [str(exe), "--model", str(args.model), "--card", "0", "--ctx", "512", "--slots", "1",
           "--mode", "lossless", "--kv", "f16", "--temp", "0", "--chat", PROMPTS[case],
           "--reasoning-effort", "low", "--gen", str(args.limit)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
    env["B70_PROMPT_LOOKUP"] = "0"
    env["B70_MUSE_UNIFORM_Q4K"] = "1"
    overrides = args.control_set if arm == "control" else args.set
    env.update(dict(item.split("=", 1) for item in overrides))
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
    tokens = list(map(int, re.search(r"^TOKENS ([\d,]+)$", text, re.M)[1].split(",")))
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
    cli.add_argument("--reference", type=Path, help="prior runs.jsonl to enforce exact IDs")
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
    args.output.mkdir(parents=True, exist_ok=False)
    identities = {}
    for role, path in (("control", args.engine), ("candidate", args.candidate or args.engine)):
        with path.open("rb") as f:
            identities[role] = hashlib.file_digest(f, "sha256").hexdigest()
    (args.output / "plan.json").write_text(json.dumps(dict(prompts=PROMPTS, params=vars(args),
                                                    engines=identities), default=str, indent=2))
    refs = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            row = json.loads(line)
            if row["tokens"] != refs.setdefault(row["case"], row["tokens"]):
                raise ValueError("Conflicting reference IDs")
        if not set(args.cases).issubset(refs):
            raise ValueError("Incomplete reference")
    with (args.output / "runs.jsonl").open("x", encoding="utf-8") as out:
        for i, arm in enumerate(args.arms):
            for case in args.cases:
                exe = args.engine if arm == "control" else (args.candidate or args.engine)
                row = sample(exe, args, case, arm, i)
                row["matches"] = row["tokens"] == refs.setdefault(case, row["tokens"])
                print(json.dumps(row), file=out, flush=True)
                print(row["name"], row["matches"], row["prefill"]["tps"], row["decode"]["tps"],
                      row["decode"]["details"], row["wall_s"], row["answer"][:160], flush=True)
                if not row["matches"] or not row["answer"] or case == "arithmetic" and row["answer"] != "63":
                    raise RuntimeError(f"Drift or incomplete answer in {row['name']}")


if __name__ == "__main__":
    main()
