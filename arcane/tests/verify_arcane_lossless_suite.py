#!/usr/bin/env python3
"""Run or audit the full 12-prompt lab workload on a single-slot Arcane worker.

The timer observes complete token lines at the CPU pipe. Tokens in a speculative
burst can have identical arrival times. Include natural stops in the digests.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import threading
import time

from arcane_probe import Worker, check_health, check_idle, journal_cursor, sha_ids, tokenize
from verify_dsv41_cold_cache import inspect_log
from verify_muse_glimmer_dflash import steps

ROOT = Path(__file__).resolve().parents[2]
SUITE = "repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json"
HARNESS = "scripts/bench-openai-realistic-suite.py"
ARMS = ("serial1", "assisted1", "assisted2", "serial2")
CAP, WINDOW = 512, 100
# A one-card DeepSeek worker can stream several GiB per answer. Leave time
# for long NVMe requests while continuing to poll for GPU faults every 2 s.
REQUEST_TIMEOUT_S = 1200
EFFORT = {"muse-glimmer": "low", "deepseek41": "none"}
VOCAB = {"muse-glimmer": 202048, "deepseek41": 129280}
CONTEXT = {"muse-glimmer": 12288, "deepseek41": 8192}
ENV = dict(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
PROTOCOL = ("Single-slot native worker ABBA, greedy Lossless, FP16 KV, G512 cap, prompt cache off. "
            "TTFT starts at F submission and ends at the first TOK, including the G2 round trip. "
            "Prompt throughput uses FED time, including first prediction. Token arrival offsets use "
            "monotonic ns from F submission. Decode uses 99 intervals on tokens 1..100. "
            "All ID digests use comma-separated decimal ASCII including any stop. "
            "Launch, tokenization and HTTP are outside the measurement. "
            "load_gib is the aggregate engine estimate. resident_kib is a snapshot after the last request, "
            "null when unavailable.")


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def weights_for(model, draft, ple):
    """Unsloth ships Engram separately as the last member of each DeepSeek split."""
    split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", model)
    if not split:
        if ple:
            raise ValueError("Expected the first DeepSeek split")
        return [model, draft]
    if not ple or not (3 <= int(split[2]) <= 1024):
        raise ValueError("Expected external Engram weights")
    return [f"{split[1]}-{i:05d}-of-{split[2]}.gguf" for i in range(1, int(split[2]))] + [ple, draft]


def weight_identity(args):
    """Hash each file once on the lab host, before any timed work or model load."""
    ple = args.ple.name if args.ple else None
    names = weights_for(args.model.name, args.draft.name, ple)
    paths = [args.model.with_name(n) for n in names[:-(2 if ple else 1)]]
    paths += ([args.ple] if args.ple else []) + [args.draft]
    cache = args.identity_cache
    cached = json.loads(cache.read_text()) if cache and cache.is_file() else {}
    result = {}
    for path in paths:
        def fingerprint():
            s = path.stat()
            return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]

        key = str(path.resolve())
        stamp = fingerprint()
        if cached.get(key, {}).get("stamp") != stamp:
            print("Checking weights", path.name, flush=True)
            sha = sha_file(path)
            if fingerprint() != stamp:
                raise RuntimeError(f"Weights changed while hashing {path}")
            cached[key] = dict(stamp=stamp, sha256=sha)
            if cache:
                save(cache, cached)
        result[path.name] = dict(bytes=stamp[2], sha256=cached[key]["sha256"])
    return result


def scripts():
    here = Path(__file__).resolve()
    return {path.name: sha_file(path) for path in (here, here.with_name("arcane_probe.py"),
            ROOT / "arcane/tests/verify_dsv41_cold_cache.py", ROOT / "arcane/tests/verify_muse_glimmer_dflash.py",
            ROOT / "arcane/serve/universal_server.py")}


def flags(report, assisted):
    parts = ["--model", report["model"], "--cards", ",".join(map(str, report["cards"])),
             "--ctx", str(report["ctx"]), "--kv", "f16", "--mode", "lossless",
             "--reasoning-effort", report["effort"]]
    if report["arch"] == "muse-glimmer":
        parts += ["--lookup", "0"]
    else:
        parts += ["--ple", report["ple"], "--xeh", "off"]
        if report["offload"]:
            parts += ["--embed-host", "--moe-host-gb", "auto"]
    if assisted:
        parts += ["--draft", report["draft"], "--spec", str(report["depth"])]
    return parts + ["--serve"]


def framing_digest(prompts, inputs, stops):
    rows = [[p["id"], p["prompt"], inputs[p["id"]]] for p in prompts]
    data = json.dumps([rows, stops], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def eos_id(line):
    values = [t[4:] for t in line.split() if t.startswith("eos=")]
    if len(values) != 1 or not re.fullmatch(r"-?\d+", values[0]):
        raise ValueError("Missing or ambiguous worker EOS")
    return int(values[0])


def resident_kib(text):
    """Add local xe memory regions, allowing the binary units used by fdinfo."""
    amounts = re.findall(r"^drm-resident-(?:vram|local)\d*:[ \t]*(\d+)(?:[ \t]+([A-Za-z]+))?[ \t]*$", text, re.M)
    scale = {"": 1, "B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
    if not amounts:
        return None
    if any(unit not in scale for _, unit in amounts):
        raise ValueError("Unknown xe memory unit")
    return (sum(int(value) * scale[unit] for value, unit in amounts) + 1023) // 1024


def device_memory(pid):
    """Snapshot per-client resident bytes from Linux xe after the last response.

    Multiple fds can refer to the same DRM client. An idle card can have a
    small allocation from Level Zero discovery. Keep the PCI addresses so the
    report consumer can select exactly the devices in the worker load line.
    """
    clients = {}
    for path in Path(f"/proc/{pid}/fdinfo").iterdir():
        try:
            text = path.read_text()
        except FileNotFoundError:
            continue
        fields = dict(re.findall(r"^drm-([\w-]+):\s*(\S+)", text, re.M))
        if fields.get("driver") != "xe":
            continue
        size = resident_kib(text)
        if size is not None:
            clients[fields["pdev"], fields["client-id"]] = size
    return {bdf: sum(size for (card, _), size in clients.items() if card == bdf)
            for bdf in sorted({key[0] for key in clients})}


def memory_report(log, resident, cards):
    line, = [line for line in log.read_text().splitlines() if line.startswith("[b70_engine] Loaded ")]
    devices = re.findall(r"(\d+) \[([0-9a-f:.]+)\]", line)
    used = re.search(r" VRAM=([0-9.]+) GiB", line)
    if not used or [int(c) for c, _ in devices] != cards:
        raise ValueError("Missing per-card memory or wrong device order")
    return dict(load_gib=float(used[1]),
                devices=[dict(card=int(card), pci=pci, resident_kib=resident.get(pci)) for card, pci in devices])


def workload():
    policy = runpy.run_path(str(ROOT / HARNESS))
    meta, prompts = policy["load_suite"](ROOT / SUITE)
    if (meta.get("system_prompt") or len(prompts) != 12 or len({x["id"] for x in prompts}) != 12
            or len({x["prompt_class"] for x in prompts}) != 6
            or any(x["prompt_class"] == "unclassified" for x in prompts)):
        raise ValueError("Expected the complete, classified lab suite")
    return policy, prompts


class TimedWorker(Worker):
    """Keep journal reads off the token reader thread, including between requests."""
    monitor = None
    failure = None

    def __enter__(self):
        super().__enter__()
        self.done = threading.Event()
        self.monitor = threading.Thread(target=self.watch, daemon=True)
        self.monitor.start()
        return self

    def watch(self):
        try:
            while not self.done.wait(2):
                check_health(self.cursor)
        except Exception as exc:
            self.failure = exc

    def poll_health(self, now):
        if self.monitor is None:
            super().poll_health(now)
        elif self.failure:
            raise self.failure

    def close(self):
        try:
            super().close()
        finally:
            if self.monitor:
                self.done.set()
                self.monitor.join()
                if self.failure:
                    raise self.failure


def server_module():
    sys.path.insert(0, str(ROOT / "arcane/serve"))
    try:
        import universal_server as server
        return server
    finally:
        sys.path.pop(0)


def server_input(worker, arch, prompt):
    """Independently match the inputs, stop IDs and effort sent through the server."""
    if arch == "muse-glimmer":
        reply = worker.command(f"TC {EFFORT[arch]} user:{prompt.encode().hex()}", "@@CHAT ").split()
        return list(map(int, reply[2:])), list(map(int, reply[1].split(",")))
    server = server_module()
    messages = [{"role": "user", "content": prompt}]
    segs, stops, thinking = server.format_chat_segments(arch, messages, reasoning_effort=EFFORT[arch])
    if thinking or stops != [server._DS41_EOS]:
        raise ValueError("Unexpected DeepSeek reasoning or stops")

    def encode(text, special):
        cmd = ("E " if special else "E0 ") + text.encode().hex()
        return list(map(int, worker.command(cmd, "@@IDS").split()[1:]))

    stop_ids = encode(stops[0], True)
    if len(stop_ids) != 1:
        raise ValueError("A single token is required for the DeepSeek end marker")
    eos = eos_id(worker.ready)
    if eos >= 0 and eos not in stop_ids:
        stop_ids.append(eos)
    return [i for text, special in segs for i in encode(text, special)], stop_ids


def request(worker, ids, stops=(), *, limit=CAP, constrained=False):
    worker.command("R")
    command = "F " + " ".join(map(str, ids))
    start = time.monotonic_ns()
    reply = worker.command(command, "@@FED ", timeout=REQUEST_TIMEOUT_S)
    words = reply.split()
    fields = dict(v.split("=", 1) for v in words[4:] if "=" in v)
    ms = float(words[3])
    if (int(words[1]) != len(ids) or int(fields["restored"]) != 0 or int(fields["eval"]) != len(ids)
            or not math.isfinite(ms) or ms <= 0):
        raise ValueError(f"Invalid or cached prefill {reply}")
    first = int(words[2])
    worker.send(" ".join(["G2", str(limit), *map(str, stops)]))
    generated, events = [], []
    stop = None
    deadline = time.monotonic() + REQUEST_TIMEOUT_S
    while True:
        msg = worker.receive(deadline)
        if msg.startswith("@@DONE "):
            break
        if stop is not None or not msg.startswith(("@@TOK ", "@@EOS ")):
            raise ValueError(f"Unexpected response {msg[:160]}")
        tid = int(msg.split()[1])
        generated.append(tid)
        if msg.startswith("@@EOS "):
            stop = tid
        else:
            events.append(worker.arrival_ns - start)
    words = msg.split()
    n, elapsed = int(words[1]), float(words[2])
    suffix = ["json_complete=1"] if constrained else []
    if (words[3:] != suffix or n != len(events) or not generated or len(generated) > limit or (stop is None and n != limit)
            or generated[0] != first or min(generated) < 0 or (stops and stop is not None and stop not in stops)
            or not math.isfinite(elapsed) or elapsed < 0 or (n and (elapsed == 0 or events[0] <= 0))
            or events != sorted(events)):
        raise ValueError(f"Invalid output count or timing {msg}")
    if n >= WINDOW and events[WINDOW - 1] <= events[0]:
        raise ValueError("First 100 tokens did not span a measurable interval")
    return dict(prompt_tokens=len(ids), input_sha256=sha_ids(ids), cached_tokens=int(fields["restored"]), prefill_ms=ms,
                prefill_tok_s=1000 * len(ids) / ms, ttft_ms=events[0] / 1e6 if n else None, completion_tokens=n,
                finish_reason="stop" if stop is not None else "length", stop_id=stop, output_sha256=sha_ids(generated),
                output_ids=generated, token_arrival_ns=events[:WINDOW], last_token_ns=events[-1] if n else None,
                done_ns=worker.arrival_ns - start, worker_generation_ms=elapsed, json_complete=bool(suffix),
                decode_tok_s=(WINDOW - 1) * 1e9 / (events[WINDOW - 1] - events[0]) if n >= WINDOW else None)


def summarize(policy, rows, prompts):
    if [(v["prompt_id"], v["prompt_class"]) for v in rows] != [(p["id"], p["prompt_class"]) for p in prompts]:
        raise ValueError("Wrong prompt set, order or class")
    failures = policy["promotion_gate_failures"](
        screening_passed=all(v["cached_tokens"] == 0 and v["match"] for v in rows),
        selected_prompt_ids=[], completed_prompt_count=len(rows), suite_prompt_count=len(prompts),
        max_tokens=CAP, metric_tokens=WINDOW, completion_counts=[v["completion_tokens"] for v in rows],
        ignore_eos=False, prompt_classes=[v["prompt_class"] for v in rows])
    stats = policy["stats"]
    balanced = policy["class_balanced_stats"]
    rates = None if failures else balanced(rows, "decode_tok_s")
    # An immediate stop has a wall time and a stop ID but no token arrival.
    # It still counts among all twelve tasks and disqualifies the decode score.
    emitted = [r for r in rows if r["completion_tokens"]]
    full = [(r["completion_tokens"] - 1) * 1e9 / (r["last_token_ns"] - r["token_arrival_ns"][0])
            for r in emitted if r["last_token_ns"] > r["token_arrival_ns"][0]]
    return dict(workload_failures=failures, decode=rates, ttft_ms=stats([v["ttft_ms"] for v in emitted]),
                prefill_tok_s=stats([v["prefill_tok_s"] for v in rows]),
                prompt_tokens=stats([v["prompt_tokens"] for v in rows]),
                decode_all_prompts=None if failures else stats([v["decode_tok_s"] for v in rows]),
                full_decode_tok_s=None if failures else stats(full),
                tok_s_wall=stats([v["completion_tokens"] * 1e9 / v["done_ns"] for v in rows]),
                tok_s_after_ttft_full=stats([v["completion_tokens"] * 1e9 / (v["done_ns"] - v["token_arrival_ns"][0])
                                             for v in emitted if v["done_ns"] > v["token_arrival_ns"][0]]),
                request_wall_ms=stats([v["done_ns"] / 1e6 for v in rows]),
                completion_tokens=sum(v["completion_tokens"] for v in rows),
                ids=sum(v["completion_tokens"] + (v["stop_id"] is not None) for v in rows))


def check_observations(row, limit=CAP):
    times = row["token_arrival_ns"]
    n, output, stop = row["completion_tokens"], row["output_ids"], row["stop_id"]
    if (type(n) is not int or not 0 <= n <= limit or not output or row["cached_tokens"] != 0 or row["match"] is not True
            or (stop is None and (row["finish_reason"] != "length" or n != limit))
            or (stop is not None and (row["finish_reason"] != "stop" or n >= limit or output[-1] != stop))
            or len(output) != n + int(stop is not None) or any(type(t) is not int or t < 0 for t in output)
            or row["output_sha256"] != sha_ids(output)
            or len(times) != min(n, WINDOW) or any(type(t) is not int or t < 1 for t in times) or times != sorted(times)
            or type(row["done_ns"]) is not int or row["done_ns"] <= 0
            or (not n and (row["ttft_ms"] is not None or row["last_token_ns"] is not None))
            or (n and (type(row["last_token_ns"]) is not int or not times[-1] <= row["last_token_ns"] <= row["done_ns"]
                       or row["ttft_ms"] != times[0] / 1e6 or (n <= WINDOW and times[-1] != row["last_token_ns"])))
            or not math.isfinite(row["prefill_ms"]) or row["prefill_ms"] <= 0
            or not math.isfinite(row["worker_generation_ms"]) or row["worker_generation_ms"] < 0
            or (n and row["worker_generation_ms"] == 0)
            # Worker elapsed times are rounded to 0.01 ms. Both lie inside the CPU wall interval.
            or (n and row["prefill_ms"] > row["ttft_ms"] + 0.01)
            or row["prefill_ms"] + row["worker_generation_ms"] > row["done_ns"] / 1e6 + 0.02
            or row["prefill_tok_s"] != 1000 * row["prompt_tokens"] / row["prefill_ms"]
            or (n < WINDOW and row["decode_tok_s"] is not None)
            or (n >= WINDOW and (times[-1] <= times[0] or
                                 row["decode_tok_s"] != (WINDOW - 1) * 1e9 / (times[-1] - times[0])))):
        raise ValueError("Invalid arrival times, termination or unverified response")


def signature(row):
    return row["output_sha256"], row["stop_id"], row["completion_tokens"], row["input_sha256"]


def check_ready(line, report, assisted):
    arch = report["arch"]
    spec = ("dflash2" if arch == "muse-glimmer" else "dspark") if assisted else "none"
    expected = dict(arch=arch, tp=len(report["cards"]), ctx=CONTEXT[arch], vocab=VOCAB[arch], kv="f16",
                    slots=1, mode="lossless", mtp=report["depth"] if assisted else 0, spec=spec, tok=1)
    fields = line.split()
    if (not fields or fields[0] != "@@READY" or
            any([f for f in fields[1:] if f.startswith(k + "=")] != [f"{k}={v}"] for k, v in expected.items())):
        raise ValueError(f"Wrong worker configuration {line}")


def depth_max(report):
    """Most proposals one step may check. Reports before the adaptive Glimmer depth have no depth_max: fixed depth."""
    return report.get("depth_max", report["depth"])


def check_config(report):
    arch, cards = report["arch"], report["cards"]
    muse = arch == "muse-glimmer"
    if (arch not in EFFORT or report["effort"] != EFFORT[arch] or report["ctx"] != CONTEXT[arch]
            or (report["depth"], depth_max(report)) not in (((3, 3), (4, 6)) if muse else ((5, 5),))
            or bool(report["ple"]) == muse
            or not report["model"] or not report["draft"] or len(set(cards)) != len(cards)
            or any(type(i) is not int or i < 0 for i in cards)
            or len(cards) not in ((1, 2, 4) if muse else (1, 2, 4, 6) if report["offload"] else (6,))
            or (muse and report["offload"])):
        raise ValueError("Expected a supported single-slot Glimmer or DeepSeek 1214 layout")


def dispatch(log, report, assisted):
    text = log.read_text()
    nr = len(report["cards"])
    if "WARN: finish_request failed" in text:
        raise ValueError("Worker failed to finish a request")
    if report["arch"] == "muse-glimmer":
        if (any(f"[Muse] Q4_K {op}: uniform (verified)" not in text for op in ("decode", "prefill"))
                or (nr > 1 and f"[TP] FP32 gather ranks={nr} via P2P " not in text)):
            raise ValueError(f"Unexpected Glimmer dispatch in {log}")
        return dict(transport="single" if nr == 1 else "p2p",
                    draft_stats=steps(text, require_mixed=False) if assisted else [])
    path = "path=epn embed_host=1 offload=1" if report["offload"] else "path=ep6 embed_host=0 offload=0"
    if path not in text or "kv=f16 row_invariant=1" not in text:
        raise ValueError(f"Unexpected DeepSeek placement in {log}")
    counters = inspect_log(log, nr, dspark=assisted) if report["offload"] else {}
    if report["offload"]:
        amounts = re.findall(r"offload rank (\d+): hits .*?direct_bytes=(\d+)", text)
        if len(amounts) != nr or {int(k) for k, _ in amounts} != set(range(nr)):
            raise ValueError("Incomplete direct I/O counters")
        for rank, size in amounts:
            counters["reads"][int(rank)]["direct_bytes"] = int(size)
    stats = []
    if assisted:
        matches = re.findall(r"spec dspark\(k=5\): (\d+) verify steps, (\d+) drafted, (\d+) accepted "
                             r".*?, (\d+) empty drafts \((\d+) reject\)", text)
        if len(matches) != 1 or int(matches[0][-1]):
            raise ValueError("Missing DSpark accounting or nonfinite drafts")
        stats.append(dict(zip(("steps", "drafted", "accepted", "empty"), map(int, matches[0][:-1]))))
    return dict(transport="epn" if report["offload"] else "ep6", draft_stats=stats, **counters)


def check_dispatch(run, report, assisted):
    nr = len(report["cards"])
    muse = report["arch"] == "muse-glimmer"
    transport = ("single" if nr == 1 else "p2p") if muse else "epn" if report["offload"] else "ep6"
    memory = run["memory"]
    if (not math.isfinite(memory["load_gib"]) or memory["load_gib"] <= 0
            or [d["card"] for d in memory["devices"]] != report["cards"]
            or len({d["pci"] for d in memory["devices"]}) != nr
            or any(d["resident_kib"] is not None and
                   (type(d["resident_kib"]) is not int or d["resident_kib"] <= 0) for d in memory["devices"])):
        raise ValueError("Missing or invalid device memory counters")
    stats = run["draft_stats"]
    # The second quality pair only measures the first 32 tokens after a
    # 512-token prompt. It may have no proposals, accept all or reject all.
    short = (run["arm"] == "assisted2" and len(run["rows"]) == 1 and "checks" in report
             and run["rows"][0].get("test") == "p512" and run["rows"][0].get("limit") == 32)
    # Glimmer emits a counter row only when the first token led to a draft step.
    drafted_rows = [row for row in run["rows"] if len(row["output_ids"]) > 1]
    if (run["transport"] != transport or len(stats) != ((len(drafted_rows) if muse else 1) if assisted else 0)
            or any(not (s["steps"] >= 0 and 0 <= s["accepted"] <= s["drafted"] <= s["steps"] * depth_max(report))
                   or any(type(s[k]) is not int for k in ("steps", "drafted", "accepted")) for s in stats)
            or (assisted and not short and
                not 0 < sum(s["accepted"] for s in stats) < sum(s["drafted"] for s in stats))):
        raise ValueError("Wrong transport or draft statistics")
    if muse and assisted:
        for row, s in zip(drafted_rows, stats, strict=True):
            if (s["steps"] <= 0 or s["steps"] + s["accepted"] + 1 != len(row["output_ids"])
                    or len(s["through"]) != 7 or any(s["through"][depth_max(report):])
                    or any(type(t) is not int or not 0 <= t <= s["steps"] for t in s["through"])
                    or sum(s["through"]) != s["accepted"] or s["through"] != sorted(s["through"], reverse=True)):
                raise ValueError("Wrong DFlash acceptance counts")
    elif assisted:
        s, = stats
        # DSpark records empty proposals separately. When just one token
        # fits, the worker performs a final serial step without a draft.
        emitted = sum(len(row["output_ids"]) - 1 for row in run["rows"])
        capped = sum(len(row["output_ids"]) == row.get("limit", CAP) for row in run["rows"])
        if (type(s["empty"]) is not int or s["empty"] < 0 or s["steps"] > s["drafted"]
                or s["steps"] + s["empty"] == 0
                or not 0 <= emitted - s["steps"] - s["accepted"] - s["empty"] <= capped):
            raise ValueError("Wrong DSpark emission counts")
    if report["offload"]:
        if (len(run["reads"]) != nr or len(run["placement"]) != nr
                or not any(p["streamed"] > 0 and r["staged_experts"] > 0 and r["direct_reads"] > 0
                           and r["direct_bytes"] > 0 for p, r in zip(run["placement"], run["reads"]))
                or any(r["buffered"] or r["fallbacks"] or type(r["direct_bytes"]) is not int
                       or r["direct_bytes"] < 0 or abs(r["direct_bytes"] / 2**20 - r["direct_mib"]) > 0.051
                       for r in run["reads"])
                or run["direct_mib"] != round(sum(r["direct_mib"] for r in run["reads"]), 1)):
            raise ValueError("Unverified direct expert reads")


def check_weights(report):
    names = weights_for(report["model"], report["draft"], report["ple"])
    weights = report["weights"]
    if (len(names) != len(set(names)) or set(weights) != set(names)
            or any(not re.fullmatch("[0-9a-f]{64}", w["sha256"])
                   or type(w["bytes"]) is not int or w["bytes"] <= 0 for w in weights.values())):
        raise ValueError("Incomplete or invalid weight identities")


def check_campaign(report):
    """Check internal consistency and local script identity. Hash the original files separately for provenance."""
    check_config(report)
    check_weights(report)
    runs, stops = report["runs"], report["stops"]
    vocab = VOCAB[report["arch"]]
    if ([r["arm"] for r in runs] != list(ARMS) or report["new_gpu_faults"] != 0 or report["environment"] != ENV
            or not stops or len(stops) != len(set(stops)) or any(type(i) is not int or not 0 <= i < vocab for i in stops)
            or not re.fullmatch("[0-9a-f]{64}", report["engine_sha256"])
            or not re.fullmatch("[0-9a-f]{40}", report["source_head"]) or report["script_sha256"] != scripts()):
        raise ValueError("Wrong model, scripts, revision, health, stop IDs or launch order")
    for run in runs:
        assisted = run["arm"].startswith("assisted")
        eos = eos_id(run["ready"])
        if ((eos >= 0 and eos not in stops) or not re.fullmatch("[0-9a-f]{64}", run["log_sha256"])
                or run["args"] != flags(report, assisted) or eos != eos_id(runs[0]["ready"]) or not 0 < run["load_s"] < 360):
            raise ValueError("Wrong stops, launch arguments, load time or missing log identity")
        check_ready(run["ready"], report, assisted)
        check_dispatch(run, report, assisted)


def audit(report):
    check_campaign(report)
    policy, prompts = workload()
    runs = report["runs"]
    expected = {p["id"] for p in prompts}
    inputs, stops = report["input_ids"], report["stops"]
    vocab = VOCAB[report["arch"]]
    if (report["suite"] != SUITE or report["suite_sha256"] != sha_file(ROOT / SUITE)
            or report["harness_sha256"] != sha_file(ROOT / HARNESS) or report["protocol"] != PROTOCOL
            or set(inputs) != expected or len(set(map(sha_ids, inputs.values()))) != len(expected)
            or report["framing_sha256"] != framing_digest(prompts, inputs, stops)
            or any(not ids or len(ids) + CAP > report["ctx"] or any(type(t) is not int or not 0 <= t < vocab for t in ids)
                   for ids in inputs.values())):
        raise ValueError("Unexpected suite provenance, prompts or formatting")
    for run in runs:
        if run["summary"] != summarize(policy, run["rows"], prompts):
            raise ValueError("Summary mismatch")
        for row, gold in zip(run["rows"], runs[0]["rows"], strict=True):
            check_observations(row)
            ids = inputs[row["prompt_id"]]
            if (row["json_complete"] is not False or signature(row) != signature(gold)
                    or row["input_sha256"] != sha_ids(ids)
                    or row["prompt_tokens"] != len(ids) or max(row["output_ids"]) >= vocab
                    or any(t in stops for t in row["output_ids"][:row["completion_tokens"]])
                    or (row["stop_id"] is not None and row["stop_id"] not in stops)):
                raise ValueError(f"Input or output drift on {row['prompt_id']}")
    return not any(r["summary"]["workload_failures"] for r in runs)


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def worker_env(base):
    # Pin card numbers to PCI order even when launched from a filtered shell.
    filters = {"ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "SYCL_DEVICE_FILTER"}
    return {k: v for k, v in base.items() if not k.startswith("B70_") and k not in filters} | ENV


def configuration(args):
    muse = args.arch == "muse-glimmer"
    # Glimmer starts each request at four proposals and adapts within 3..6.
    depth, ctx, effort = (4 if muse else 5), CONTEXT[args.arch], EFFORT[args.arch]
    cards = list(map(int, args.cards.split(",")))
    env = worker_env(os.environ)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = dict(engine_sha256=sha_file(args.engine), arch=args.arch, model=args.model.name, draft=args.draft.name,
                  ple=args.ple.name if args.ple else None, cards=cards, ctx=ctx, depth=depth,
                  depth_max=depth + 2 if muse else depth, offload=args.offload,
                  started_utc=time.strftime("%FT%TZ", time.gmtime()), environment=ENV,
                  effort=effort, runs=[], script_sha256=scripts(), source_head=head)
    check_config(report)
    report["weights"] = weight_identity(args)
    paths = {p.name: p for p in (args.model, args.draft, args.ple) if p}
    return report, paths, env


def run(args):
    policy, prompts = workload()
    check_idle()
    cursor = journal_cursor()
    report, paths, env = configuration(args)
    report.update(suite=SUITE, suite_sha256=sha_file(ROOT / SUITE), harness_sha256=sha_file(ROOT / HARNESS),
                  protocol=PROTOCOL)
    runs, baseline = report["runs"], {}
    effort, ctx = report["effort"], report["ctx"]
    ids = {p["id"]: tokenize(args.engine, args.model, p["prompt"], env, effort=effort) for p in prompts}
    if any(len(t) + CAP > ctx for t in ids.values()) or len(set(map(sha_ids, ids.values()))) != len(prompts):
        raise ValueError("Expected distinct prompts and enough headroom to generate 512 tokens")
    report["input_ids"] = ids
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    for arm in ARMS:
        assisted = arm.startswith("assisted")
        launch = flags(report, assisted)
        cmd = [args.engine, *(paths.get(k, k) for k in launch[:-1])]  # Worker appends --serve.
        log = args.output / f"{arm}.log"
        print(time.strftime("%H:%M:%S"), args.arch, args.cards, arm, flush=True)
        with TimedWorker(cmd, env, log, cursor) as w:
            check_ready(w.ready, report, assisted)
            rows = []
            run = dict(arm=arm, ready=w.ready, load_s=w.load_s, rows=rows, args=launch)
            runs.append(run)
            for p in prompts:
                chat, stops = server_input(w, args.arch, p["prompt"])
                if chat != ids[p["id"]] or not stops or stops != report.setdefault("stops", stops):
                    raise ValueError(f"CLI and server framing or stop IDs differ for {p['id']}")
            report["framing_sha256"] = framing_digest(prompts, ids, stops)
            for p in prompts:
                key = p["id"]
                row = dict(prompt_id=key, prompt_class=p["prompt_class"], **request(w, ids[key], stops))
                row["match"] = signature(row) == baseline.setdefault(key, signature(row))
                rows.append(row)
                save(out, report)
                print(time.strftime("%H:%M:%S"), arm, key, row["completion_tokens"], row["finish_reason"],
                      round(row["decode_tok_s"] or 0, 2), row["match"], flush=True)
                if not row["match"]:
                    raise RuntimeError(f"Lossless mismatch on {key} {arm}")
                check_observations(row)
            resident = device_memory(w.proc.pid)
        run["memory"] = memory_report(log, resident, report["cards"])
        run["log_sha256"] = sha_file(log)
        run.update(dispatch(log, report, assisted))
        check_dispatch(run, report, assisted)
        run["summary"] = summarize(policy, rows, prompts)
        save(out, report)
    check_health(cursor)
    check_idle()
    report["new_gpu_faults"] = 0
    complete = audit(report)
    save(out, report)
    print("LOSSLESS_SUITE_IDENTITY_PASS", "WORKLOAD_PASS" if complete else "SHORT_OUTPUT_HOLD")
    for run in runs:
        print(run["arm"], (run["summary"]["decode"] or {}).get("median"), run["summary"]["ids"])


def live_options(p):
    p.add_argument("--engine", type=Path, default=ROOT / "arcane/build/b70_engine")
    p.add_argument("--arch", choices=tuple(EFFORT))
    p.add_argument("--model", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--ple", type=Path)
    p.add_argument("--offload", action="store_true")
    p.add_argument("--identity-cache", type=Path, help="Local weight digest cache keyed by inode, size and timestamps")
    p.add_argument("--cards")
    p.add_argument("--output", type=Path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-only", type=Path, help="Check report consistency against the original source checkout offline")
    live_options(p)
    p.add_argument("--hash-only", action="store_true", help="Prepare weight hashes without starting a worker")
    args = p.parse_args()
    if args.hash_only:
        if not args.model or not args.draft:
            p.error("--hash-only requires --model and --draft")
        print(json.dumps(weight_identity(args), indent=2))
    elif args.check_only:
        print("WORKLOAD_PASS" if audit(json.loads(args.check_only.read_text())) else "SHORT_OUTPUT_HOLD")
    else:
        if not all((args.model, args.draft, args.output, args.cards, args.arch)):
            p.error("For a live run specify --arch, --model, --draft, --cards and --output")
        run(args)
