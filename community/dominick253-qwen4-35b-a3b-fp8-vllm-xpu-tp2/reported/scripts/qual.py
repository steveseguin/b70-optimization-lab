#!/usr/bin/env python3
"""Quality gate for an OpenAI-compatible endpoint (Qwen4 on vLLM XPU).

  qual.py <base_url> <tag> <outdir> [--gsm N] [--needle TOKENS] [--conc C]

1. gsm8k: first N test questions, greedy (temperature 0), reasoning_effort=low,
   answer = last number in content; score vs gold.
2. needle: five passkeys at depths 5/30/50/70/95 % in a ~TOKENS-token haystack;
   the model must return all five (exact). Reports prompt tokens and latency.
3. tool call: one weather tool, require a parsed tool_calls entry with valid JSON args.
Writes <outdir>/<tag>-qual.json.
"""
import argparse, concurrent.futures as cf, json, random, re, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("tag"); ap.add_argument("outdir")
ap.add_argument("--gsm", type=int, default=200)
ap.add_argument("--needle", type=int, default=200000)
ap.add_argument("--conc", type=int, default=32)
ap.add_argument("--gsm-file", default="/bench/gsm8k_test.jsonl")
a = ap.parse_args()


def chat(messages, max_tokens=4096, timeout=3600, **extra):
    body = {"model": "Intel", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, **extra}
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d, time.time() - t


out = {"tag": a.tag, "base": a.base, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

# 1. gsm8k
rows = [json.loads(l) for l in open(a.gsm_file)][: a.gsm]
num = re.compile(r"-?\d[\d,]*\.?\d*")


def gsm_one(row):
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    try:
        d, _ = chat([{"role": "user", "content": row["question"] +
                      "\nSolve it and give the final answer as a plain number on the last line."}],
                    reasoning_effort="low")
        c = d["choices"][0]["message"].get("content") or ""
        nums = [n.replace(",", "").rstrip(".") for n in num.findall(c)]
        pred = nums[-1] if nums else ""
        ok = pred != "" and abs(float(pred) - float(gold)) < 1e-6
        return ok, d["choices"][0]["finish_reason"], d["usage"]["completion_tokens"]
    except Exception as e:  # noqa: BLE001
        return False, f"error:{e}", 0

t0 = time.time()
with cf.ThreadPoolExecutor(a.conc) as ex:
    res = list(ex.map(gsm_one, rows))
out["gsm8k"] = {"n": len(res), "correct": sum(r[0] for r in res),
                "acc": round(sum(r[0] for r in res) / max(1, len(res)), 4),
                "finish": {k: sum(1 for r in res if r[1] == k) for k in {r[1] for r in res}},
                "completion_tokens": sum(r[2] for r in res), "wall_s": round(time.time() - t0, 1)}
print("gsm8k", out["gsm8k"], flush=True)

# 2. multi-needle long context
rnd = random.Random(1234)
words = ("river stone cloud lantern harbor meadow copper violet signal orchard timber "
         "compass glacier ember thistle quarry beacon falcon marble willow").split()
keys = [str(rnd.randint(10000, 99999)) for _ in range(5)]
# ~1.3 tokens/word in this filler; size by words, then report the server's count.
n_words = int(a.needle / 1.35)
filler = [rnd.choice(words) for _ in range(n_words)]
for i, depth in enumerate([0.05, 0.30, 0.50, 0.70, 0.95]):
    filler.insert(int(len(filler) * depth), f". Note {i+1}: the passkey number {i+1} is {keys[i]}. ")
prompt = (" ".join(filler) + "\n\nList the five passkey numbers (1 to 5) hidden in the text above, "
          "one per line as 'passkey N: value'.")
try:
    d, dt = chat([{"role": "user", "content": prompt}], max_tokens=2048, reasoning_effort="low")
    c = d["choices"][0]["message"].get("content") or ""
    found = [k for k in keys if k in c]
    out["needle"] = {"prompt_tokens": d["usage"]["prompt_tokens"], "found": len(found), "of": 5,
                     "latency_s": round(dt, 1), "finish": d["choices"][0]["finish_reason"],
                     "content": c[:400]}
except Exception as e:  # noqa: BLE001
    out["needle"] = {"error": str(e)}
print("needle", out["needle"], flush=True)

# 3. tool call
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                         "required": ["city"]}}}]
try:
    d, dt = chat([{"role": "user", "content": "What's the weather in Paris right now?"}],
                 max_tokens=1024, tools=tools, tool_choice="auto", reasoning_effort="low")
    m = d["choices"][0]["message"]
    tc = m.get("tool_calls") or []
    args = json.loads(tc[0]["function"]["arguments"]) if tc else None
    out["tool"] = {"ok": bool(tc) and tc[0]["function"]["name"] == "get_weather"
                   and isinstance(args, dict) and "paris" in str(args.get("city", "")).lower(),
                   "args": args, "finish": d["choices"][0]["finish_reason"]}
except Exception as e:  # noqa: BLE001
    out["tool"] = {"ok": False, "error": str(e)}
print("tool", out["tool"], flush=True)
json.dump(out, open(f"{a.outdir}/{a.tag}-qual.json", "w"), indent=1)
