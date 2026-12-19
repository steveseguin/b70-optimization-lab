#!/usr/bin/env python3
"""Cold 1214 Lossless verification and throughput with 1024-row prompt chunks.

Run on idle Arc Pro B70s. Serial traces contain model predictions and are
local diagnostics. Use a new output directory with 2 GiB of free space.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import time

from arcane_probe import Worker, check_health, check_idle, journal_cursor, sha_ids
from verify_dsv41_cold_cache import CONFIGS, MODELS, draft_activity, inspect_log
from verify_dsv41_row_cone import FILES, SAMPLE, SOURCE, inputs
from verify_dsv41_offload_row_cone import REQUESTS, save, summary

EDGES = (513, 1023, 1025, 1666, 8191)
TOKENS = {**{n: 128 for n in REQUESTS}, **{n: 16 for n in EDGES}, 3053: 64, 1025: 64, 1666: 64, 8191: 1}
WIDTHS = (512, 1024)
LAYERS, EXPERTS, TOP_K, SOURCE_WIDTH, VOCAB = 40, 384, 6, 640, 129280


def prompt_set(engine, model, env):
    result = inputs(engine, model, env)
    for n in EDGES:
        # Keep the entire chat suffix and task. Distinct sources for the
        # restored 1666 case and mode switch on 1025 prevent a cache hit.
        src = result[8192 if n == 8191 else 4096 if n == 1025 else 2048]
        result[n] = src[:n - 96] + src[-96:]
    return {n: result[n] for n in (*EDGES, *REQUESTS)}


def chunks(n, width, start=0):
    return [(pos, min(n - pos, width)) for pos in range(start, n, width)]


def skipped(n, width):
    return sum(rows * min(19, max(0, (n - pos - rows - 1) // 127)) for pos, rows in chunks(n, width))


def route_layers(path, widths):
    # The per-layer sequence must be independent of how inputs are batched.
    layers = [bytearray() for _ in range(LAYERS)]
    with path.open("rb") as raw:
        for rows in widths:
            for index in range(LAYERS):
                if raw.read(12) != struct.pack("<iii", index, rows, 0):
                    raise ValueError(f"Wrong route header at layer {index}, width {rows}")
                ids = raw.read(rows * TOP_K * 4)
                if len(ids) != rows * TOP_K * 4 or max(memoryview(ids).cast("I")) >= EXPERTS:
                    raise ValueError(f"Incomplete or invalid route at layer {index}")
                layers[index].extend(ids)
        if raw.read(1):
            raise ValueError(f"Unexpected additional routes in {path}")
    return layers


def state_identity(path, prompts, gold=None):
    """Read all source rows and predictions, checking the raw data before hashing."""
    sources, logits = hashlib.sha256(), hashlib.sha256()
    n_rows = n_predictions = 0
    with path.open("rb") as raw:
        def read(n, digest, name, element_bytes):
            data = raw.read(n)
            if len(data) != n:
                raise ValueError(f"Missing state bytes in {path} at {raw.tell()}")
            if gold is not None:
                ref = gold.read(n)
                if ref != data:
                    delta = next((i for i, (a, b) in enumerate(zip(data, ref)) if a != b), len(ref))
                    position = p["prompt_tokens"] + j - 1
                    if name == "source20" and j == 0:
                        position = delta // (SOURCE_WIDTH * element_bytes)
                    raise ValueError(f"State mismatch at byte {raw.tell() - n + delta} in {path} "
                                     f"(P{p['prompt_tokens']}, prediction {j + 1}, position {position}, "
                                     f"{name} element {delta // element_bytes})")
            digest.update(data)
            return data

        for p in prompts.values():
            for j in range(p["n"] + int(p["eos"])):
                rows = 1 if j else p["prompt_tokens"]
                halfs = read(rows * SOURCE_WIDTH * 2, sources, "source20", 2)
                scores = read(VOCAB * 4, logits, "logits", 4)
                if gold is None and (any((h & 0x7c00) == 0x7c00 for h in memoryview(halfs).cast("H"))
                                     or not all(map(math.isfinite, memoryview(scores).cast("f")))):
                    raise ValueError(f"Nonfinite source data or logits in {path}")
                n_rows += rows
                n_predictions += 1
        if raw.read(1) or (gold is not None and gold.read(1)):
            raise ValueError("Unexpected serial trace length")
    return dict(source20_halfs=n_rows * SOURCE_WIDTH, source20_sha256=sources.hexdigest(),
                prediction_floats=n_predictions * VOCAB, logits_sha256=logits.hexdigest())


def signature(p):
    return p["n"], p["eos"], p["sha256"]


def feed(w, ids, restored=0):
    w.command("R")
    reply = w.command("F " + " ".join(map(str, ids)), "@@FED ", timeout=900)
    words = reply.split()
    options = dict(t.split("=", 1) for t in words[4:] if "=" in t)
    if (int(words[1]) != len(ids) or int(options["restored"]) != restored or not 0 <= int(words[2]) < VOCAB
            or int(options["eval"]) != len(ids) - restored or not 0 < float(words[3]) < 900000):
        raise ValueError(f"Unexpected prefill {reply}")
    return int(words[2])


def check_worker(w, nr, draft):
    expected = {f"tp={nr}", "kv=f16", "mode=lossless", "ctx=8192", "arch=deepseek41",
                "mtp=5" if draft else "mtp=0", "spec=dspark" if draft else "spec=none"}
    if not expected.issubset(w.ready.split()):
        raise ValueError(w.ready)


def schedule(capacity, width, cone):
    if width not in WIDTHS or capacity not in WIDTHS or width > capacity:
        raise ValueError("Invalid prompt width")
    return dict(B70_DSV41_MAX_CHUNK=str(capacity), B70_DSV41_PREFILL_CHUNK=str(width),
                B70_DSV41_OFFLOAD_WIDE=str(int(capacity > 512)), B70_DSV41_CAUSAL_CONE_PREFILL=str(int(cone)),
                B70_DSV41_ROW_CONE_PREFILL="1", B70_DSV41_OFFLOAD_ROW_CONE="1", B70_DSV41_CONE_RAMP256="0")


def trace_chunks(text):
    return [(int(p), int(n)) for p, n in re.findall(r"\[DeepSeek41\] chunk pos=(\d+) M=(\d+) ", text)]


def check_dispatch(path, nr, draft, capacity, width, expected_skip, *, scored=True):
    stats = inspect_log(path, nr, dspark=draft)
    text = path.read_text()
    ready = re.search(r"vram phase=ready .*?min_free=([0-9.]+)", text)
    if (f"max_chunk={capacity} prefill_chunk={width} ctx=8192" not in text or not ready
            or "path=epn embed_host=1 offload=1" not in text or "failed to flush" in text
            or f"p2p_edges={nr*(nr-1)}/{nr*(nr-1)}" not in text):
        raise ValueError(f"Wrong placement, allocation or prefill cap in {path}")
    count = re.search(r"causal_cone_pf skipped (\d+) block passes, (\d+) block rows", text)
    actual_skip = int(count[2]) if count else 0
    if actual_skip != expected_skip:
        raise ValueError(f"{path} skipped {actual_skip} instead of {expected_skip} rows")
    promos = list(map(int, re.findall(r"(\d+) promotions", text)))
    if len(promos) != nr:
        raise ValueError("Missing promotion counter")
    if draft:
        stats.update(draft_activity(text, scored=scored))
    placement, = re.findall(r"^\[DeepSeek41\] (EP placement n=.+)$", text, re.M)
    if not placement.startswith(f"EP placement n={nr} "):
        raise ValueError("Wrong expert parallel rank count")
    return dict(**stats, skipped_rows=actual_skip, promotions=sum(promos), minimum_ready_gib=float(ready[1]),
                layer_placement=placement)


def check_chunks(path, expected):
    actual = trace_chunks(path.read_text())
    if actual != expected:
        i = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
        raise ValueError(f"{path} chunk {i} differs: {actual[i:i+5]} vs {expected[i:i+5]}")


def modes(args, env, cmd, audit, prompts, baseline, cursor, nr):
    """Check an odd partial restore and width changes on reset. Exclude all timing."""
    cfg = dict(schedule(1024, 1024, False), B70_DSV41_TRACE="1", B70_HOST_CACHE="1", B70_HOST_CACHE_MIN="128",
               B70_HOST_CACHE_MB="64", B70_DSV41_HC_PROFILE="1")
    log = args.output / "modes.log"
    expected = chunks(641, 1024) + chunks(1666, 1024, start=641)
    print(time.strftime("%H:%M:%S"), args.config, "restore, mode switches", flush=True)
    with Worker(cmd, dict(env, **cfg), log, cursor) as w:
        check_worker(w, nr, True)
        feed(w, prompts[1666][:641])
        first = feed(w, prompts[1666], 641)
        restored = w.generate_after_feed(first, TOKENS[1666])
        if signature(restored) != baseline[1666]:
            raise ValueError("Partial-source restore changed outputs")
        for mode, cap in ((1, 512), (0, 1024)):
            w.command("R")
            w.command(f"O mode {mode}")
            first = feed(w, prompts[1025])
            expected += chunks(1025, cap)
        if signature(w.generate_after_feed(first, TOKENS[1025])) != baseline[1025]:
            raise ValueError("Lossless output changed on return from Balanced")
    # Ignore draft decoding after each F, while retaining every prefill chunk including a last single row.
    actual = [(p, m) for p, m in trace_chunks(log.read_text()) if p < 1025]
    if actual != [c for c in expected if c[0] < 1025] or "hc_restore pos=641 " not in log.read_text():
        raise ValueError(f"Prompt widths after reset or partial restore changed: {actual}")
    text = log.read_text()
    if "chunk pos=1665 M=1 " not in text or "chunk pos=641 M=1024 " not in text:
        raise ValueError("Wrong unaligned chunk on prefix restore")
    counters = check_dispatch(log, nr, True, 1024, 1024, 0, scored=False)
    audit["modes"] = dict(restore=641, evaluated=1025, chunk_limits=[1024, 512, 1024],
                          restored_sha256=restored["sha256"], match=True, flags=cfg, dspark=counters["dspark"])


def profiles(args, env, cmd, prompts, baseline, cursor, nr):
    """Check recording and loading with no access to an existing expert profile."""
    results = []
    for action in ("save", "load"):
        for enabled in (0, 1):
            path = args.output / f"test{enabled}.xeh"
            log = args.output / f"profile_{action}{enabled}.log"
            if path.exists() != (action == "load"):
                raise FileExistsError(path)
            flags = {f"B70_DSV41_XEH_{action.upper()}": str(path),
                     "B70_DSV41_OFFLOAD_ROW_CONE": str(enabled), "B70_DSV41_OFFLOAD_WIDE": str(enabled),
                     "B70_DSV41_MAX_CHUNK": str(512 << enabled)}
            print(time.strftime("%H:%M:%S"), args.config, "profile", action, enabled, flush=True)
            with Worker(cmd, dict(env, **flags), log, cursor) as w:
                check_worker(w, nr, True)
                w.command("R")
                w.command(SAMPLE)
                row = w.generate(prompts[3053], TOKENS[3053], prefill_timeout=900)
                if signature(row) != baseline[3053]:
                    raise ValueError(f"Profile affected the output in {log}")
            text = log.read_text()
            event = "expert profile saved to " if action == "save" else "explicit loaded "
            # The original schedule over P3053 uses one 512-row chunk, nine
            # chunks of 256, and the remaining 237 rows.
            if (event + str(path) not in text or "max_chunk=512 prefill_chunk=512 " not in text
                    or "cone_ramp256=1 " not in text or "13824 block rows" not in text):
                raise ValueError(f"Profile guard did not keep the original schedule in {log}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if results and results[0]["profile_sha256"] != digest:
                raise ValueError("Recorded expert visits changed")
            results.append(dict(action=action, requested_width=512 << enabled, actual_width=512,
                                skipped_rows=13824, match=True, sha256=row["sha256"], profile_sha256=digest))
    return results


def compare_reference(path, report, baseline):
    ref = json.loads(path.read_text())
    other = ref["runs"][0]
    if (ref["new_gpu_faults"] or other.get("policy") != "full" or ref["sample"] != SAMPLE
            or ref["engine_sha256"] != report["engine_sha256"]
            or any(report[k] != ref[k] for k in ("model", "ple", "draft", "source_revision"))):
        raise ValueError("Expected a healthy all-layer serial worker on the same weights and inputs")
    for n in REQUESTS:
        label = "sample" if n == 3053 else str(n)
        if (report["input_sha256"][str(n)] != ref["input_sha256"][str(n)]
                or signature(other["prompts"][label]) != baseline[n]):
            raise ValueError(f"Mismatch vs resident scores at P{n}")


def run(args):
    check_idle()
    cursor = journal_cursor()
    quant, nr = CONFIGS[args.config]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B70_", "ONEAPI_DEVICE_SELECTOR"))}
    env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_HOST_CACHE="0", B70_PROF="0")
    model, = (args.models / MODELS[quant]).glob("*-00001-of-*.gguf")
    ple = args.models / "engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
    draft = args.models / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
    cards = ",".join(map(str, range(nr)))
    cmd = [args.engine, "--model", model, "--ple", ple, "--cards", cards, "--ctx", "8192",
           "--kv", "f16", "--mode", "lossless", "--xeh", "off", "--embed-host", "--moe-host-gb", "auto"]
    assisted = cmd + ["--draft", draft, "--spec", "5"]
    prompts = prompt_set(args.engine, model, env)
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    with args.engine.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    baseline, placements, runs, proof = {}, {}, [], []
    report = dict(engine_sha256=digest, config=args.config, model=model.name, draft=draft.name, ple=ple.name,
                  cards=cards, started_utc=time.strftime("%FT%TZ", time.gmtime()), source_revision=SOURCE,
                  input_sha256={str(n): sha_ids(t) for n, t in prompts.items()}, sources=FILES, sample=SAMPLE,
                  protocol="Fresh processes, Lossless, FP16 KV, 8192 context, xeh off, no prompt reuse. "
                           "First two serial arms record source-20, all logits and routes on all 40 layers. "
                           "Third runs the new schedule with source and logits capture. "
                           "Score only DSpark k=5 ABBA, G128 except seeded P3053 G64. "
                           "Triples show control, candidate, percentage change. Throughput excludes load.",
                  matched_capacity=args.matched_capacity, serial=proof, runs=runs)
    ref_routes = None
    phases = [("serial512", 1024, 512, False), ("serial1024", 1024, 1024, False),
              ("serialOptimized", 1024, 1024, True)]
    if args.confirm:
        # Predeclare two more independent workers. Any differing byte in
        # any arm still stops the gate before any timings are collected.
        phases += [("serialStandard", 512, 512, True), ("serialRepeat", 1024, 1024, True)]
        report["protocol"] += " Additional serial checks cover the default allocation and a fresh wide worker."
    if not args.identity_only:
        for arm in ("A1", "B1", "B2", "A2"):
            width = 512 if arm.startswith("A") else 1024
            phases.append((arm, 1024 if args.matched_capacity else width, width, True))
    for arm, capacity, width, cone in phases:
        live = arm.startswith(("A", "B"))
        if arm == "A1":
            modes(args, env, assisted, report, prompts, baseline, cursor, nr)
            save(out, report)
        flags = schedule(capacity, width, cone)
        log = args.output / (arm + ".log")
        trace = args.output / (arm + ".state")
        route = args.output / (arm + ".routes")
        extra = {}
        if not live:
            extra.update(B70_DSV41_TRACE="1", B70_DSV41_SERIAL_TRACE=str(trace))
            if not cone:
                extra["B70_DSV41_ROUTE_TRACE"] = str(route)
        lengths = REQUESTS if live else tuple(prompts)
        expected = []
        print(time.strftime("%H:%M:%S"), args.config, arm, "cap", capacity, "width", width, flush=True)
        with Worker(assisted if live else cmd, dict(env, **flags, **extra), log, cursor) as w:
            check_worker(w, nr, live)
            result = dict(arm=arm, flags=flags, load_s=w.load_s, prompts={})
            (runs if live else proof).append(result)
            for n in lengths:
                if n == 3053:
                    w.command("R")
                    w.command(SAMPLE)
                if n == 8191:
                    first = feed(w, prompts[n])
                    eos = f"eos={first}" in w.ready.split()
                    p = dict(prompt_tokens=n, n=int(not eos), eos=eos, sha256=sha_ids([first]), first_prediction=first)
                else:
                    p = w.generate(prompts[n], TOKENS[n], prefill_timeout=900)
                p["match"] = signature(p) == baseline.setdefault(n, signature(p))
                result["prompts"][str(n)] = p
                expected += chunks(n, width) + [(n + i, 1) for i in range(p["n"] + int(p["eos"]) - 1)]
                save(out, report)
                print(time.strftime("%H:%M:%S"), arm, n, p["n"], p.get("prefill_tok_s"), p.get("decode_tok_s"),
                      p["match"], flush=True)
                if not p["match"]:
                    raise ValueError(f"Mismatch vs full serial at {arm} P{n}")
        skip = sum(skipped(n, width) for n in lengths) if cone else 0
        result.update(check_dispatch(log, nr, live, capacity, width, skip))
        key = (live, capacity)
        layout = result["placement"], result["layer_placement"]
        if layout != placements.setdefault(key, layout):
            raise ValueError(f"Placement changed for cap {capacity} at {arm}")
        if not live:
            check_chunks(log, expected)
            if arm == "serial512":
                if args.resident:
                    compare_reference(args.resident, report, baseline)
                    report["resident_match"] = True
                state = state_identity(trace, result["prompts"])
            else:
                with (args.output / "serial512.state").open("rb") as gold:
                    state = state_identity(trace, result["prompts"], gold)
            if state != report.setdefault("state", state):
                raise ValueError("Different source state or predictions")
            result["state_match"] = True
            if not cone:
                routes = route_layers(route, [n for _, n in expected])
                if ref_routes is None:
                    ref_routes = routes
                if routes != ref_routes:
                    raise ValueError("Expert IDs differ")
                report["routes"] = dict(expert_ids=sum(map(len, routes)) // 4,
                                        sha256=hashlib.sha256(b"".join(routes)).hexdigest())
                result["routes_match"] = True
            print(arm, "source and target predictions match", state["prediction_floats"], flush=True)
        save(out, report)
    if args.identity_only:
        modes(args, env, assisted, report, prompts, baseline, cursor, nr)
    else:
        result = report["summary"] = summary(runs, ["512", "1024"])
        # A different allocation can move the worker to a different DSpark
        # policy. Keep the observed results but require a matched-capacity
        # comparison before attributing a gain to the new prompt schedule.
        result["draft_work_match"] = all(r["dspark"] == runs[0]["dspark"] for r in runs)
        result["speed_gate"] = (result["draft_work_match"]
                                and min(result["prefill_tok_s"][str(n)][2] for n in (2048, 4096)) >= 15
                                and result["throughput_change_pct"] >= 10
                                and result["decode_tok_s"]["mean"][2] >= -3)
        print(result)
    if args.profiles:
        report["profiles"] = profiles(args, env, assisted, prompts, baseline, cursor, nr)
    check_health(cursor)
    check_idle()
    report["new_gpu_faults"] = 0
    save(out, report)
    print("WIDE_IDENTITY_PASS", "SPEED_PASS" if report.get("summary", {}).get("speed_gate") else "SPEED_HOLD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resident", type=Path, help="Fresh IQ2 report from verify_dsv41_row_cone.py")
    parser.add_argument("--profiles", action="store_true", help="Check fresh profile writes and reads separately")
    parser.add_argument("--matched-capacity", action="store_true", help="Give the narrow arm the same allocation")
    parser.add_argument("--confirm", action="store_true", help="Also check 512/512 and another 1024/1024 worker")
    parser.add_argument("--identity-only", action="store_true", help="Skip the speed comparison")
    run(parser.parse_args())
