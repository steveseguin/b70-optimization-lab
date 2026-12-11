#!/usr/bin/env python3
"""Capture exact prompt/committed IDs for replay_prompt_lookup.cpp, without HTTP.

Input: one NAME PROMPT_ID... row per request (IDs already templated and encoded).
Stdout: NAME PROMPT_COUNT PROMPT_IDS... COMMITTED_IDS...; keep both files local.
This starts a local Arcane process only when explicitly run with a model.
"""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))
from universal_server import EngineWorker


def read_prompts(path):
    prompts = []
    seen = set()
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            name, *raw_ids = parts
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in seen:
                raise ValueError(f"line {line_number}: invalid or duplicate request name")
            if not raw_ids or any(not re.fullmatch(r"[0-9]{1,10}", t) for t in raw_ids):
                raise ValueError(f"line {line_number}: expected one or more decimal token IDs")
            ids = [int(t) for t in raw_ids]
            if any(t > 2**31 - 1 for t in ids):
                raise ValueError(f"line {line_number}: token ID out of range")
            seen.add(name)
            prompts.append((name, ids))
    if not prompts:
        raise ValueError("no prompts")
    return prompts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine-bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ple", default="")
    p.add_argument("--cards", required=True)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("prompts", type=Path)
    args = p.parse_args()
    try:
        if args.ctx < 4 or not 3 <= args.max_tokens < args.ctx:
            raise ValueError("need 3 <= --max-tokens < --ctx")
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.cards):
            raise ValueError("expected comma-separated card indices")
        cards = [int(c) for c in args.cards.split(",")]
        if len(set(cards)) != len(cards):
            raise ValueError("duplicate card index")
        prompts = read_prompts(args.prompts)
        if any(len(ids) + args.max_tokens > args.ctx for _, ids in prompts):
            raise ValueError("a prompt plus --max-tokens exceeds --ctx")

        worker = EngineWorker(
            engine_bin=args.engine_bin, on_card=None, card=cards[0],
            cards=",".join(map(str, cards)), gguf=args.model, ctx=args.ctx, kv="f16",
            mtp=0, slots=1, ple=args.ple, mode="lossless", decode_wire="f32",
        )
        rows = []
        try:
            if (worker.arch != "qwen4exp" or worker.mtp != 0 or worker.spec_kind != "none"
                    or worker.slots != 1 or worker.mode != "lossless" or worker.wire != "f32"):
                raise RuntimeError("expected plain lossless Qwen4, one slot, f32 wire")
            if any(len(ids) + args.max_tokens > worker.ctx for _, ids in prompts):
                raise RuntimeError("a prompt plus --max-tokens exceeds the worker's effective context")
            if not worker.has_native_tok:
                raise RuntimeError("worker does not expose the native vocabulary")
            vocab_size = len(worker.load_vocab_pieces())
            if any(t >= vocab_size for _, ids in prompts for t in ids):
                raise ValueError("a prompt token ID is outside the worker vocabulary")
            for name, ids in prompts:
                output = []
                count, stop_reason = worker.generate_with_reason(ids, args.max_tokens, [], output.append)
                if not 3 <= count == len(output) <= args.max_tokens:
                    raise RuntimeError(f"{name}: need 3 to {args.max_tokens} committed IDs")
                if any(not 0 <= tid < vocab_size for tid in output):
                    raise RuntimeError(f"{name}: committed ID out of range")
                rows.append(" ".join(map(str, [name, len(ids), *ids, *output])))
                print(f"{name}: {len(ids)} prompt, {count} committed, {stop_reason}", file=sys.stderr)
        finally:
            worker.close()

        print("\n".join(rows))
    except (OSError, RuntimeError, ValueError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
