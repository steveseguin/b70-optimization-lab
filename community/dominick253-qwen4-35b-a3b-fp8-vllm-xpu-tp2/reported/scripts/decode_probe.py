#!/usr/bin/env python3
"""Realistic-text decode probe: N concurrent streaming chat requests, per-stream decode tok/s.
Usage: decode_probe.py BASE_URL CONC MAX_TOKENS [ROUNDS]
Decode tok/s per stream = (completion_tokens-1)/(t_last - t_first). Aggregate = sum tokens / wall of decode overlap."""
import json, os, sys, time, threading, urllib.request
BASE, CONC, MAXT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 1
PROMPTS = [
 "Write a complete, well-commented Python implementation of a thread-safe LRU cache with TTL expiry, plus unit tests.",
 "Explain in detail how TCP congestion control works, covering slow start, congestion avoidance, fast retransmit, CUBIC and BBR.",
 "Write a Rust program that parses a CSV file of transactions and prints per-account balances, with error handling and tests.",
 "Describe the history of the Roman Republic from 509 BC to 27 BC, focusing on its political institutions and their evolution.",
 "Write a TypeScript React component for a sortable, filterable data table with pagination, and explain the design choices.",
]
def one(i, out):
    body = {"model": "Intel", "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
            "max_tokens": MAXT, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {}, "ignore_eos": os.environ.get("NATURAL") != "1"}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); tf = tl = None; usage = None; nchunks = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for ch in d.get("choices", []):
                dl = ch.get("delta", {})
                if dl.get("content") or dl.get("reasoning") or dl.get("reasoning_content"):
                    now = time.time(); tf = tf or now; tl = now; nchunks += 1
    ct = usage["completion_tokens"]
    out[i] = dict(ttft=tf - t0, decode_tps=(ct - 1) / (tl - tf), ct=ct, t_first=tf, t_last=tl, prompt=usage["prompt_tokens"])
for rnd in range(ROUNDS):
    out = {}; th = [threading.Thread(target=one, args=(i, out)) for i in range(CONC)]
    [t.start() for t in th]; [t.join() for t in th]
    start = min(o["t_first"] for o in out.values()); end = max(o["t_last"] for o in out.values())
    agg = sum(o["ct"] for o in out.values()) / (end - min(o["t_first"] - o["ttft"] for o in out.values()))
    per = [round(o["decode_tps"], 1) for o in out.values()]
    print(json.dumps(dict(conc=CONC, max_tokens=MAXT, per_stream_decode_tps=per, mean_stream=round(sum(per)/len(per),1),
          agg_out_tps_wall=round(agg, 1), agg_decode_sum=round(sum(per),1), ttft=[round(o["ttft"],2) for o in out.values()])))
