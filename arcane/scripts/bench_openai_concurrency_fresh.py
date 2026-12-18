#!/usr/bin/env python3
"""Run fresh OpenAI concurrency arms with disjoint warmups and explicit cache evidence.

    python3 -B arcane/scripts/bench_openai_concurrency_fresh.py --tokenizer PATH \\
        --concurrencies 4,2 --warmups 1 --require-zero-cached-nonshared --output-json run.json

Prompt hashes cover the exact UTF-8 completion prompt or canonical JSON chat messages.
Uniqueness is checked within a sweep. Change --prompt-salt between sweeps on a
persistent server. Only server usage can establish whether prefixes were reused.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import runpy
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


HARNESS_VERSION = "openai-concurrency-fresh-v1"
# Reuse the pinned prompt builder and timing summary without running its sweep.
_LEGACY = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/bench-openai-concurrency.py")
)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_fields(usage: dict[str, Any]) -> dict[str, Any]:
    """A reported null or invalid standard value must not fall through to a zero."""
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and "cached_tokens" in details:
        source = "usage.prompt_tokens_details.cached_tokens"
        value = details["cached_tokens"]
    elif "cached_tokens" in usage:
        source = "usage.cached_tokens"
        value = usage["cached_tokens"]
    else:
        source = value = None

    if type(value) is not int or value < 0:
        value = None
        status = "unknown"
    else:
        status = "reported_zero" if value == 0 else "reported_positive"
    return {"cached_tokens": value, "cached_tokens_source": source, "cache_status": status}


def cache_evidence(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum known counts only. A zero total alone cannot establish a cold run."""
    counts = [row["cached_tokens"] for row in records]
    reported = [n for n in counts if n is not None]
    return {
        "unknown_count": len(counts) - len(reported),
        "zero_count": reported.count(0),
        "positive_count": sum(n > 0 for n in reported),
        "total_cached_tokens": sum(reported),
        "cached_tokens_all_zero": bool(counts) and counts.count(0) == len(counts),
    }


def build_prompts(args: argparse.Namespace, tokenizer: Any):
    seen = set()
    prefix_hash = None

    def make(label: str) -> dict[str, Any]:
        nonlocal prefix_hash
        prompt = _LEGACY["build_prompt"](
            tokenizer, args.prompt_tokens, label, args.shared_prefix_tokens, args.prompt_salt
        )
        if args.shared_prefix_tokens:
            prefix, separator, tail = prompt.partition("\n\n")
            if not prefix or not separator or not tail:
                raise ValueError("invalid shared prefix or user turn")
            current_hash = sha256(prefix)
            if prefix_hash is not None and prefix_hash != current_hash:
                raise ValueError("shared prefix changed between requests")
            prefix_hash = current_hash
        else:
            prefix, tail = "", prompt

        if args.api_mode == "chat":
            messages = []
            if prefix:
                messages.append({"role": "system", "content": prefix})
            messages.append({"role": "user", "content": tail})
            inputs = {"messages": messages}
            digest = sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")))
        else:
            inputs = {"prompt": prompt}
            digest = sha256(prompt)
        # Truncation or tokenizer normalization can erase even a unique label.
        if digest in seen:
            raise ValueError(
                f"duplicate prompt at {label}, increase the unique prompt token budget"
            )
        seen.add(digest)
        return {
            "prompt_id": label,
            "prompt_sha256": digest,
            "shared_prefix_sha256": prefix_hash,
            "inputs": inputs,
        }

    warmups = [make(f"w0-{i}") for i in range(args.warmups)]
    arms = {n: [make(f"c{n}-{i}") for i in range(n)] for n in args.concurrency}
    return warmups, arms, prefix_hash


def stream_events(response):
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if not line.endswith(b"\n"):
                raise ValueError("incomplete SSE response (unterminated [DONE])")
            return
        yield json.loads(data)
    raise ValueError("incomplete SSE response (missing [DONE])")


def complete(args: argparse.Namespace, item: dict[str, Any], cap: int, seed: int) -> dict[str, Any]:
    payload = {
        **item["inputs"],
        "model": args.model,
        "max_tokens": cap,
        "temperature": 0,
        "top_p": 1.0,
        "seed": seed,
        "stream": args.stream,
        "ignore_eos": True,
    }
    if args.stream:
        payload["stream_options"] = {"include_usage": True}
    endpoint = "chat/completions" if args.api_mode == "chat" else "completions"
    request = urllib.request.Request(
        f"{args.base_url}/v1/{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    usage = {}
    parts = []
    finish_reasons = []
    first = None
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        events = stream_events(response) if args.stream else [json.load(response)]
        for event in events:
            if event.get("error") is not None:
                raise ValueError("endpoint returned a completion error")
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                reason = choice.get("finish_reason")
                if reason is not None:
                    finish_reasons.append(reason)
                if args.api_mode == "chat":
                    message = choice.get("delta" if args.stream else "message") or {}
                    text = message.get("content")
                else:
                    text = choice.get("text")
                if text:
                    if args.stream and first is None:
                        first = time.perf_counter()
                    parts.append(text)
    end = time.perf_counter()
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if (
        type(prompt) is not int
        or prompt <= 0
        or type(completion) is not int
        or completion != cap
        or type(total) is not int
        or total != prompt + completion
    ):
        raise ValueError(f"{item['prompt_id']} returned missing or inconsistent token usage")
    # The request asks for one plain-text choice. A usage report or transport
    # sentinel alone does not prove it completed successfully.
    if finish_reasons not in (["length"], ["stop"]):
        raise ValueError(f"{item['prompt_id']} returned missing or unexpected finish reason")
    if not parts:
        raise ValueError(f"{item['prompt_id']} returned no generated text")
    text = "".join(parts)
    elapsed = end - start
    after_first = end - first if first is not None else None
    return {
        "prompt_id": item["prompt_id"],
        "prompt_sha256": item["prompt_sha256"],
        "shared_prefix_sha256": item["shared_prefix_sha256"],
        "seed": seed,
        "started_s": start,
        "first_text_at_s": first,
        "ended_s": end,
        "elapsed_s": elapsed,
        "ttft_s": first - start if first is not None else None,
        "post_ttft_s": after_first,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "tok_s_out_wall": completion / elapsed,
        "tok_s_out_after_ttft": completion / after_first if after_first else None,
        "tok_s_total_wall": total / elapsed,
        "chunks": len(parts),
        "sha256": sha256(text),
        "text_preview": text[:160],
        "usage": usage,
        **cache_fields(usage),
    }


def run(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    warmups, arms, prefix_hash = build_prompts(args, tokenizer)
    model_info = None
    if args.model is None:
        model_info = _LEGACY["request_json"](f"{args.base_url}/v1/models", args.timeout)["data"][0]
        args.model = model_info["id"]

    warmup_records = [
        complete(args, item, min(64, args.output_tokens), args.seed + i)
        for i, item in enumerate(warmups)
    ]
    output = {
        "harness_version": HARNESS_VERSION,
        "base_url": args.base_url,
        "model": args.model,
        "model_info": model_info,
        "api_mode": args.api_mode,
        "stream": args.stream,
        "tokenizer": args.tokenizer,
        "requested_prompt_tokens": args.prompt_tokens,
        "requested_output_tokens": args.output_tokens,
        "prompt_salt": args.prompt_salt,
        "shared_prefix_tokens": args.shared_prefix_tokens,
        "shared_prefix_sha256": prefix_hash,
        "warmups": args.warmups,
        "warmup_records": warmup_records,
        "warmup_cache_evidence": cache_evidence(warmup_records),
        "warmup_prompt_sha256s": [item["prompt_sha256"] for item in warmups],
        "measured_prompt_sha256s": [item["prompt_sha256"] for arm in arms.values() for item in arm],
        "arm_order": args.concurrency,
        "scenarios": {},
        "require_zero_cached_nonshared": args.require_zero_cached_nonshared,
        "cache_check_failures": [],
    }
    for n, arm in arms.items():
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futures = [
                pool.submit(complete, args, item, args.output_tokens, args.seed + n * 1000 + i)
                for i, item in enumerate(arm)
            ]
            records = [future.result() for future in futures]
        records.sort(key=lambda row: row["started_s"])
        summary = _LEGACY["summarize"](records)
        evidence = cache_evidence(records)
        output["scenarios"][f"c{n}"] = {
            "concurrency": n,
            "records": records,
            "summary": summary,
            "cache_evidence": evidence,
        }
        if (
            args.require_zero_cached_nonshared
            and not prefix_hash
            and not evidence["cached_tokens_all_zero"]
        ):
            output["cache_check_failures"].append(f"c{n}")
        print(json.dumps({"concurrency": n, "cache_evidence": evidence, **summary}))

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output_json}")
    if output["cache_check_failures"]:
        failed = ", ".join(output["cache_check_failures"])
        print(f"expected explicit zero cached_tokens for non-shared arms {failed}", file=sys.stderr)
        return 1
    return 0


def parse_counts(value: str) -> list[int]:
    counts = [int(x) for x in value.split(",")]
    if any(n < 1 for n in counts):
        raise argparse.ArgumentTypeError("concurrency must be positive")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", help="Default to the first model from /v1/models")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--api-mode", choices=("chat", "completions"), default="chat")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompt-tokens", type=int, default=2048)
    parser.add_argument(
        "--shared-prefix", action="store_true", help="Share half the prompt by default"
    )
    parser.add_argument("--shared-prefix-tokens", type=int, default=0)
    parser.add_argument("--prompt-salt", default="")
    parser.add_argument("--output-tokens", "--max-tokens", type=int, default=512)
    parser.add_argument(
        "--concurrency",
        "--concurrencies",
        action="extend",
        type=parse_counts,
        required=True,
        help="Repeat or give comma-separated counts in sweep order",
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=20260606)
    parser.add_argument("--output-json", "--out", type=Path, required=True)
    parser.add_argument(
        "--require-zero-cached-nonshared",
        action="store_true",
        help="Fail after saving if a non-shared measurement reports reuse or lacks explicit zero",
    )
    args = parser.parse_args(argv)
    if args.warmups < 0 or min(args.prompt_tokens, args.output_tokens, args.timeout) <= 0:
        parser.error("warmups must be nonnegative and token counts and timeout must be positive")
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("concurrency counts must be unique")
    if args.shared_prefix and not args.shared_prefix_tokens:
        args.shared_prefix_tokens = max(1, args.prompt_tokens // 2)
    if not 0 <= args.shared_prefix_tokens < args.prompt_tokens:
        parser.error("shared prefix must leave room for a unique user turn")
    args.base_url = args.base_url.rstrip("/")
    try:
        return run(args)
    except (ImportError, OSError, ValueError, http.client.HTTPException) as exc:
        parser.exit(1, f"benchmark failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
