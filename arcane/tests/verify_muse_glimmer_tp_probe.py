#!/usr/bin/env python3
"""Compare Glimmer's one-card residuals, logits and picks with TP2 and TP4 on both transports."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from arcane_probe import journal_cursor
from muse_glimmer_probe import probe_env, run_probe, serial_ids

CONFIGS = ((1, 0, False), (1, 0, True), (2, 1, True), (2, 0, True), (4, 1, True), (4, 0, True))
BOUNDARIES = [127, 2047, 4095, 6143, 8191]


def inspect(path, tp, peer, uniform, prompt, *, legacy=False):
    text = path.read_text()
    checkpoints = [int(pos) for pos in re.findall(r"^CHECK position=(\d+)", text, re.M)]
    if checkpoints != BOUNDARIES or "MUSE_GPU_OK faults=0" not in text:
        raise ValueError(f"Missing positions or health check in {path}")
    if "[Muse] Q4_K decode: uniform (verified)" not in text:
        raise ValueError(f"Expected verified Q4_K kernel in {path}")
    marker = "uniform (verified)" if uniform else "generic"
    if f"[Muse] Q4_K prefill: {marker}" not in text:
        raise ValueError(f"Unexpected prefill dispatch in {path}")
    if tp > 1:
        pattern = f"COLUMN_GATHER_PASS shapes=3 widths=7 phases=2 ranks={tp} p2p={peer}"
        if text.count(pattern) != 2 or f"REUSE_PASS packets=320 ranks={tp}" not in text:
            raise ValueError(f"Missing transport, reuse or exception recovery checks in {path}")
    # One prompt, verification widths 1..8, seven prefill tails, four full
    # eight-row checks and 8+7 rows at the rollback boundary.
    verify = sum(range(1, 9)) + 4 * 8 + 15
    logits = 1 + 7 + verify
    residuals = prompt + sum((8, 31, 32, 33, 127, 128, 256)) + verify
    # Older saved probes stored only residuals and logits. New runs also
    # compare every softcapped pick and prove the split branch was taken.
    coverage = dict(ranks=tp, passes=22, residuals=residuals * 53 * 6656, logits=logits * 202048)
    head = {} if legacy else dict(picks=logits, split_rows=(verify + int(prompt == 1)) if tp > 1 else 0,
                                  fused=int(peer))
    fields = dict(**coverage, **head, reference=int(not uniform))
    expected = "MUSE_TP_PASS " + " ".join(f"{k}={v}" for k, v in fields.items())
    if [line for line in text.splitlines() if line.startswith("MUSE_TP_PASS ")] != [expected]:
        raise ValueError(f"Unexpected output coverage in {path}")
    return dict(tp=tp, transport=("single" if tp == 1 else "p2p" if peer else "host"), passes=22,
                residual_rows=residuals, logit_rows=logits, residuals=coverage["residuals"], logits=coverage["logits"],
                reference=not uniform, uniform_prefill=uniform, **head)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--probe", type=Path)
    p.add_argument("--rows", type=Path, required=True, help="Output from verify_muse_glimmer_rows.py")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    source, digest = serial_ids(args.rows, "code")
    prompt = int(source.read_text().split()[0])
    if not args.check_only:
        if not args.probe or not args.model:
            p.error("Provide --model and --probe to run the tests.")
        args.output.mkdir(parents=True)
        cursor = journal_cursor()
    out = args.output / "report.json"
    saved = json.loads(out.read_text()) if args.check_only else None
    legacy = args.check_only and "picks" not in saved["runs"][0]
    gold = args.output / "one.bin"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    runs = []
    for tp, peer, uniform in CONFIGS:
        path = args.output / f"{tp}{peer}{int(uniform)}.log"
        if not args.check_only:
            # Poisoning old SWA rows disables fused residuals. Retain that
            # check on the host path and exercise the production path on P2P.
            env = probe_env(B70_TP_P2P=str(peer), B70_GEMMA4_SWA_RING_POISON_OLD="off" if peer else "nan",
                            B70_XMX_PREFILL="1", B70_MUSE_UNIFORM_PREFILL=str(int(uniform)))
            cmd = [args.probe, args.model, str(tp), gold]
            if uniform:
                cmd.append("--compare")
            print(f"Checking TP{tp} peer={peer} prefill={int(uniform)}", flush=True)
            run_probe(cmd, env, source, path, cursor)
        run = inspect(path, tp, peer, uniform, prompt, legacy=legacy)
        runs.append(dict(**run, log_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if gold.stat().st_size != 4 * (runs[0]["residuals"] + runs[0]["logits"] + runs[0].get("picks", 0)):
        raise ValueError("Unexpected reference size")
    with gold.open("rb") as src:
        raw = hashlib.file_digest(src, "sha256").hexdigest()
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError("Input changed during verification")
    result = dict(runs=runs, reference_sha256=raw, input_sha256=source_hash, forced_serial_ids_sha256=digest,
                  boundaries=BOUNDARIES,
                  random_shapes=3, random_widths=[1, 4, 7, 8, 31, 32, 256], reuse_packets=320, new_gpu_faults=0)
    if args.check_only:
        if result != saved:
            raise ValueError("Saved probe, logs or serial input do not match the original comparison")
    else:
        out.write_text(json.dumps(result, indent=2) + "\n")
    print("MUSE_TP_PROBE_PASS", raw)


if __name__ == "__main__":
    main()
