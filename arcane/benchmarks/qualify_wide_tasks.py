#!/usr/bin/env python3
"""Paired wide HTTP qualification for #566 and #564. Run under run_neo2644.sh.

Use --cards 5 for 1x, or e.g. --cards 0,1,2,3 --replicas 4 for C64.
Fresh server per arm/cell. Smoke is one diagnostic pass, never a comparison.
--mock-url expects /health and streaming /v1/chat/completions. X-Wide-Arm
identifies the simulated arm. No native checks or device access in mock mode.
"""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import platform
import random
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path("/mnt/fast-ai/llm-models")
QWEN = "qwen4-566"
INK = "inkling-564"
CHECKPOINT = {
    QWEN: MODELS / "Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    INK: MODELS / "Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf",
}
WIDE, PREFILL, Q4 = "B70_QWEN4_WIDE_FAST", "B70_QWEN4_PREFILL_FAST", "B70_INK_WIDE_KV_Q4"
FAMILIES = ("json", "code", "retrieval", "exact")
RING = 1152
RING_DECODE_STEPS = 32
RING_OUTPUT_TOKENS = 1 + RING_DECODE_STEPS
RING_POSITIONS = ("early", "middle", "late")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Task:
    key: str
    family: str
    prompt: str
    expected: object
    position: str = ""


def code_fixture(i, rng):
    k = rng.randint(2, 11)
    spec, oracle = [
        (f"sum of elements strictly greater than {k}", lambda xs: sum(x for x in xs if x > k)),
        (f"number of elements divisible by {k}", lambda xs: sum(x % k == 0 for x in xs)),
        (f"sum of squares of the last {k} elements", lambda xs: sum(x*x for x in xs[-k:])),
        (f"number of adjacent pairs whose absolute difference is >= {k}",
         lambda xs: sum(abs(x-y) >= k for x, y in zip(xs, xs[1:]))),
        (f"sum of index times element for zero-based indices divisible by {k}",
         lambda xs: sum(j*x for j, x in enumerate(xs) if j % k == 0)),
        (f"sum of the {k} smallest elements (all if fewer)", lambda xs: sum(sorted(xs)[:k])),
    ][i % 6]
    cases = [[], [k], [-k, 0, k, k+1, k], list(range(-15, 17))]
    cases += [[rng.randint(-30, 30) for _ in range(n)] for n in (3, 9, 19, 42)]
    return (f"Write def solve(xs) for a list of integers returning the {spec}. "
            "Return zero for an empty list. Give one fenced python code block only. "
            "No imports, attributes or helpers. Allowed builtins: sum, len, range, abs, min, max, sorted, zip, enumerate.",
            [(xs, oracle(xs)) for xs in cases])


def battery(seed, length, workload, per_cat=10, limit=None):
    """Round-robin so even tiny samples cover all families. Lengths are token targets."""
    shared = workload == "shared_prefix"
    facts = []
    for i in range(per_cat):
        rng = random.Random(f"needle/{seed}/{i}")
        facts.append((f"event_{i:04d}", ("RX" if i % 2 == 0 else "") + str(rng.randrange(10**7, 10**8))))
    tasks = []
    for i in range(per_cat):
        for family in FAMILIES:
            if limit and len(tasks) >= limit:
                return tasks
            key = f"{family}-{i}"
            rng = random.Random(f"{seed}/{key}")
            a, b, c = rng.randint(31, 891), rng.randint(11, 93), rng.randint(2, 9)
            position = ""
            if family == "json":
                tool = ("reserve", "dispatch", "retry")[i % 3]
                expected = {"name": tool, "arguments": {"id": f"T{a}-{b}", "count": c, "urgent": bool(i % 2)}}
                question = (f"Call {tool} with id T{a}-{b}, count {c}, urgent {str(bool(i%2)).lower()}. "
                            'Return only a JSON object with exactly "name" (tool string) and "arguments" '
                            'containing only "id" (string), "count" (integer 1..9), "urgent" (boolean).')
            elif family == "code":
                question, expected = code_fixture(i, rng)
            elif family == "retrieval":
                label, expected = facts[i]
                position = RING_POSITIONS[i % len(RING_POSITIONS)]
                question = f"Return only the exact value of {label} in the log."
            else:
                question, expected = [
                    (f"Compute ({a} - {b}) * {c} + {b}.", str((a-b)*c+b)),
                    (f"Reduce {a}/{b} + 1/{c} to lowest terms (p/q or integer).", str(Fraction(a, b)+Fraction(1, c))),
                    (f"Join ID, {a} and {b} in reverse order using underscores.", f"{b}_{a}_ID"),
                    (f"Compute the nonnegative remainder of {a} * {b} divided by {c}.", str(a*b % c)),
                ][i % 4]
                question += " Return the answer only."

            # All shared requests see the same facts, including distractors.
            tag = "common" if shared else key
            noise = random.Random(f"{seed}/{length}/{tag}")
            lines = [f"session {tag} {noise.randrange(10**8)}"]
            count = max(6, (length - 70 - (len(facts) if shared else 1)*12)//9)
            for _ in range(count):
                op, obj = noise.choice(("read", "write", "check", "load")), noise.choice(("file", "cache", "block"))
                lines.append(f"log {op} {obj} {noise.randrange(100, 999)} status ok")
            for j in sorted(range(len(facts)), key=lambda k: k % 3, reverse=True):
                label, value = facts[j]
                if shared or (family == "retrieval" and j == i):
                    lines.insert(1 + int(count*(.06, .50, .94)[j % 3]), f"{label}={value}")
            prompt = "\n".join(lines) + f"\nEnd of log. Request {key}.\n{question}"
            tasks.append(Task(key, family, prompt, expected, position))
    return tasks


# Only pure operations on numbers and local collections. No attribute access,
# imports, arbitrary callees, decorators, annotations, defaults or introspection.
def assertion_child():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (128 << 20, 128 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
    source, cases = json.load(sys.stdin)
    allowed = (ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.If, ast.IfExp,
               ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.Name, ast.Load, ast.Store,
               ast.Constant, ast.List, ast.Tuple, ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp,
               ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd, ast.Compare,
               ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.BoolOp, ast.And, ast.Or,
               ast.Not, ast.Call, ast.keyword, ast.ListComp, ast.GeneratorExp, ast.comprehension)
    safe = {f.__name__: f for f in (sum, len, range, abs, min, max, sorted, zip, enumerate)}
    try:
        tree = ast.parse(source)
        fn, = tree.body
        if (not isinstance(fn, ast.FunctionDef) or fn.name != "solve" or fn.decorator_list
                or fn.returns or getattr(fn, "type_params", []) or fn.args.defaults or fn.args.kwonlyargs
                or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs or len(fn.args.args) != 1
                or fn.args.args[0].annotation):
            return 2
        for node in list(ast.walk(fn))[1:]:
            if not isinstance(node, allowed):
                return 2
            if isinstance(node, ast.Constant) and type(node.value) not in (int, bool):
                return 2
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                return 2
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in safe):
                return 2
        scope = {"__builtins__": safe}
        exec(compile(tree, "<fixture>", "exec"), scope)
        for xs, expected in cases:
            answer = scope["solve"](xs)
            if type(answer) is not int or answer != expected:
                return 1
        return 0
    except (SyntaxError, ValueError, RecursionError):
        return 2
    except Exception:
        return 3


def check_code(text, cases, timeout=5):
    match = re.fullmatch(r"```(?:python|py)\s*\n([\s\S]+?)\n```", text.strip(), re.I)
    if not match or len(text) > 8192:
        return "code_format"
    with tempfile.TemporaryDirectory() as cwd:
        try:
            rc = subprocess.run([sys.executable, "-ISB", str(Path(__file__).resolve()), "--assertions"],
                                cwd=cwd, env={}, timeout=timeout, input=json.dumps([match[1], cases]),
                                text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:
            return "timeout"
    return {0: None, 1: "assertion", 2: "unsafe_or_syntax"}.get(rc, "runtime")


def unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def validate(task, text):
    text = text.strip()
    if task.family == "code":
        return check_code(text, task.expected)
    if task.family == "json":
        try:
            obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
        except (ValueError, RecursionError):
            return "json_parse"
        if not isinstance(obj, dict) or obj.keys() != {"name", "arguments"} or type(obj["name"]) is not str:
            return "schema"
        args = obj["arguments"]
        if (not isinstance(args, dict) or args.keys() != {"id", "count", "urgent"}
                or type(args["id"]) is not str or type(args["urgent"]) is not bool
                or type(args["count"]) is not int or not 1 <= args["count"] <= 9):
            return "schema"
        return None if obj == task.expected else "wrong_fields"
    return None if text == task.expected else "wrong_answer"


def reject_constant(name):
    raise ValueError(name)


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    center = k + z*z/2
    half = z * math.sqrt(k*(1-k/n) + z*z/4)
    return [max(0., (center-half)/(n+z*z)), min(1., (center+half)/(n+z*z))]


def mcnemar(a, b):
    n = a+b
    if n == 0:
        return 1.
    tail = min(a, b)
    if n < 1024:
        return min(1., 2 * sum(math.comb(n, i) for i in range(tail+1)) / (1 << n))
    # Log-space sum avoids int->float overflow when n >= 1024.
    log_denom = n * math.log(2.)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom for i in range(tail+1)]
    m = max(terms)
    p_one = math.exp(m) * sum(math.exp(t - m) for t in terms)
    return min(1., 2 * p_one)


def schedule(order, seed):
    rng = random.Random(seed)
    if order == "random":
        return "".join(rng.sample("AB", 2) + rng.sample("AB", 2))
    return "ABBA" if order == "abba" else rng.choice(("ABBA", "BAAB"))


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError("unmatched task IDs")
    counts = dict.fromkeys(("both_pass", "a_only", "b_only", "both_fail"), 0)
    for k in a:
        counts[("both_fail", "b_only", "a_only", "both_pass")[2*int(a[k])+int(b[k])]] += 1
    return dict(counts, mcnemar_p=mcnemar(counts["a_only"], counts["b_only"]))


def percentiles(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(len(ordered)*p/100)-1] if ordered else None for p in (50, 95)}


def ragged(worker, n):
    """Compare W outputs to isolated slot-zero controls under identical input prefixes."""
    batches = [[(s, 0, 500+s) for s in range(n-1)],
               [(s, 1, 700+s) for s in range(n-1)] + [(n-1, 0, 500+n-1)],
               [(0, 2, 900)]]
    worker.reset()
    actual = [worker.wide_step(rows) for rows in batches]
    controls = [[] for _ in batches]
    for slot in range(n):
        worker.reset()
        for j, rows in enumerate(batches):
            for s, pos, token in rows:
                if s == slot:
                    controls[j].append(worker.wide_step([(0, pos, token)])[0])
    worker.reset()
    return {"widths": list(map(len, batches)), "actual": actual, "controls": controls,
            "mismatches": [[j, row[0]] for j, rows in enumerate(batches)
                           for row, a, b in zip(rows, actual[j], controls[j], strict=True) if a != b]}


def prefix_probe(worker, ink):
    ids = list(range(300, 380))
    worker.reset()
    result = {}
    cache = worker.capabilities.get("wide_cache") == "1"
    if cache:
        cold, target = worker.wide_restore_prefix(0, ids, 64)
        worker.wide_chunk_step(0, 0, ids[:64], False)
        control = worker.wide_chunk_step(0, 64, ids[64:], True)
        restored, _ = worker.wide_restore_prefix(1, ids)
        continued = worker.wide_chunk_step(1, restored, ids[restored:], True)
        result.update(cold=cold, target=target, restored=restored,
                      continuation_ok=cold == 0 and restored == target == 64 and continued == control)
    else:
        result["cache"] = "SKIPPED wide_cache unavailable"
    worker.reset()
    mode = ["lossless", "balanced", "speed"].index(worker.mode)
    other = 1 if mode != 1 else 2

    def switch(m):
        with worker.lock:
            worker._write_all(f"O mode {m}\n".encode())
            reply = worker._readline_bytes().strip()
        if reply not in (b"@@OK", b"@@ERR bad_option"):
            raise RuntimeError(f"unexpected mode reply {reply!r}")
        return reply == b"@@OK"

    if ink:
        result["mode_change_rejected"] = not switch(other)
    else:
        if not switch(other):
            raise RuntimeError("mode switch after reset failed")
        if cache:
            result["cross_mode_restored"] = worker.wide_restore_prefix(0, ids)[0]
        worker.reset()
        if not switch(mode):
            raise RuntimeError("mode restoration failed")
        if cache:
            worker.wide_chunk_step(0, 0, ids[:64], False)
            result["round_trip_ok"] = worker.wide_chunk_step(0, 64, ids[64:], True) == control
    worker.reset()
    return result


def select_ring_inputs(inputs, smoke=False):
    """Select one retrieval from each intended log distance, independent of ID width."""
    by_position = {}
    numbered = []
    for key in inputs:
        match = re.fullmatch(r"retrieval-(0|[1-9][0-9]*)", key)
        if match is None:
            raise ValueError(f"invalid ring retrieval key {key!r}")
        numbered.append((int(match[1]), key))
    for index, key in sorted(numbered):
        position = RING_POSITIONS[index % len(RING_POSITIONS)]
        by_position.setdefault(position, key)
    missing = [position for position in RING_POSITIONS if position not in by_position]
    if not by_position or (missing and not smoke):
        raise ValueError(f"ring replay missing retrieval positions: {', '.join(missing)}")
    return [(by_position[position], position) for position in RING_POSITIONS if position in by_position]


def ring_probe(worker, tokenizer, ids, stop_ids, server):
    # Replay a real retrieval prompt, extending a log line so that the very
    # first decode row wraps. Continue fixed steps even if a chat stop arrives.
    end = math.ceil(len(ids)/RING)*RING
    if end + RING_DECODE_STEPS > worker.ctx:
        raise ValueError("increase --ctx for ring replay")
    cut = next(j for j in range(20, len(ids)) if b"\n" in tokenizer.piece_bytes(ids[j]))
    padding = worker.encode_text(" pending", False)
    prompt = ids[:cut] + (padding*(end-len(ids)))[:end-len(ids)] + ids[cut:]
    if len(prompt) != end:
        raise ValueError("ring replay padding did not reach the boundary")
    # The original HTTP handler maps structural marker IDs even when their
    # native vocab pieces are empty, and separates reasoning from content.
    # Obtain the same markers before starting the replay.
    markers = server.inkling_marker_ids(tokenizer, worker=worker)
    worker.reset()
    for pos in range(0, end, 512):
        next_id = worker.wide_chunk_step(0, pos, prompt[pos:pos+512], pos+512 >= end)
    if type(next_id) is not int or next_id < 0:
        raise ValueError("invalid initial ring output ID")
    output = [next_id]
    for pos in range(end, end+RING_DECODE_STEPS):
        step = worker.wide_step([(0, pos, output[-1])])
        if len(step) != 1 or type(step[0]) is not int or step[0] < 0:
            raise ValueError(f"invalid ring output ID at position {pos}")
        output.extend(step)
    decoder = server.Utf8StreamDecoder()
    splitter = server.InklingStreamSplitter()
    raw, reasoning, visible = [], [], []
    stop_token = None
    stops = set(stop_ids)

    def emit(piece):
        r, v = splitter.push(piece)
        reasoning.append(r)
        visible.append(v)

    # The fixed-horizon ID trace is intentionally never shortened. Only
    # the judged answer ends at the original HTTP request's stop IDs.
    for token in output:
        if token in stops:
            stop_token = token
            break
        piece = tokenizer.piece_bytes(token)
        raw.append(piece)
        marker = markers.get(token)
        emit(decoder.flush() + marker if marker is not None else decoder.push(piece))
    emit(decoder.flush())
    r, v = splitter.flush()
    reasoning.append(r)
    visible.append(v)
    return dict(input_ids_sha256=digest(prompt), boundary=end, last_position=pos, output_ids=output,
                stop_ids=sorted(stops), stop_token_id=stop_token, raw_piece_text=b"".join(raw).decode(errors="replace"),
                reasoning_text="".join(reasoning), text="".join(visible).strip())

def worker_server(trace, profile, smoke, ring, argv):
    """Instrument only this server process. No alternate inference or routing path."""
    sys.path.insert(0, str(ROOT / "serve"))
    import universal_server as server

    original_handler = server.make_http_handler
    generate = server.ReplicaWorker.generate_with_reason
    state = threading.local()
    inputs = {}
    lock = threading.Lock()

    def emit(**record):
        with lock, trace.open("a") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)

    def observed(replica, prompt_ids, max_tokens, stop_ids, on_token, **kwargs):
        output = []

        def observe(tid):
            output.append(tid)
            on_token(tid)

        result = generate(replica, prompt_ids, max_tokens, stop_ids, observe, **kwargs)
        key = state.key
        if ring and key.startswith("retrieval-"):
            with lock:
                inputs[key] = (list(prompt_ids), list(stop_ids))
        emit(key=key, input_ids_sha256=digest(prompt_ids), output_ids=output, replica=replica.index)
        return result

    def handler(**kwargs):
        class Handler(original_handler(**kwargs)):
            def do_POST(self):
                state.key = self.headers.get("X-Request-Id", "")
                return super().do_POST()

        for replica in kwargs["pool"].replicas:
            eng = replica.engine
            emit(pid=eng.proc.pid, card=eng.card_spec, pci=eng.capabilities.get("pci_bdfs"))
        Listener.pool = kwargs["pool"]
        Listener.tokenizer = kwargs["tok"]
        return Handler

    class Listener(server.ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            # Only after all client threads have drained and the parent has
            # explicitly marked HTTP success. Never probe on startup failure.
            if not trace.with_suffix(".done").exists():
                return
            for replica in self.pool.replicas:
                if replica.scheduler is not None:
                    replica.scheduler.close()
                w = replica.engine
                probe = {"card": w.card_spec}
                if profile == QWEN:
                    probe["ragged"] = ragged(w, w.slots)
                if not smoke:
                    probe["prefix"] = prefix_probe(w, profile == INK)
                if ring and replica.index == 0:
                    probe["ring"] = {key: dict(ring_probe(w, self.tokenizer, *inputs[key], server),
                                               position=position)
                                     for key, position in select_ring_inputs(inputs, smoke)}
                emit(native=probe)

    server.ReplicaWorker.generate_with_reason = observed
    server.make_http_handler = handler
    server.ThreadingHTTPServer = Listener
    return server.main(argv)


def effective_kv(requested, health, log, expect_q4, replicas):
    marker = "overrides q8_0 with asymmetric Q4 KV"
    count = log.count(marker)
    if count and count != replicas:
        raise RuntimeError("inconsistent Q4 startup evidence across replicas")
    observed = health.get("effective_kv", health.get("kv"))
    if count:
        if health.get("effective_kv", "q4") != "q4" or requested != "q8_0":
            raise RuntimeError("conflicting Q4 evidence")
        observed = "q4"
    if observed != ("q4" if expect_q4 else requested):
        raise RuntimeError(f"unverified KV format: requested={requested}, observed={observed}, Q4={expect_q4}")
    return observed


def request(url, path, arm, timeout, body=None, key=""):
    headers = {"Content-Type": "application/json", "X-Request-Id": key, "X-Wide-Arm": arm}
    req = urllib.request.Request(url.rstrip("/") + path, headers=headers,
                                 data=None if body is None else json.dumps(body).encode())
    return urllib.request.urlopen(req, timeout=timeout)


def health(url, arm):
    with request(url, "/health", arm, 3) as response:
        return json.load(response)


def complete(url, arm, task, settings, timeout, start):
    body = dict(settings, messages=[{"role": "user", "content": task.prompt}])
    data = dict(key=task.key, family=task.family, position=task.position, request_sha256=digest(body),
                dispatch_ms=(time.monotonic()-start)*1000)
    chunks, stamps, usage = [], [], None
    finish = None
    with request(url, "/v1/chat/completions", arm, timeout, body, task.key) as response:
        for line in response:
            now = time.monotonic()
            if now-start > timeout:
                raise TimeoutError(task.key)
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if event.get("error") is not None:
                raise ValueError(f"SSE error for {task.key}: {event['error']!r}")
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                has_text = bool(delta.get("content") or delta.get("reasoning_content"))
                reason = choice.get("finish_reason")
                if finish is not None and (has_text or reason is not None):
                    raise ValueError(f"content or second finish after terminal event for {task.key}")
                if has_text:
                    stamps.append(now)
                chunks.append(delta.get("content") or "")
                if reason is not None:
                    if reason not in ("stop", "length"):
                        raise ValueError(f"unexpected finish reason for {task.key}: {reason!r}")
                    finish = reason
            if event.get("usage") is not None:
                if finish is None or usage is not None:
                    raise ValueError(f"missing terminal or duplicate usage for {task.key}")
                usage = event["usage"]
        else:
            raise ValueError(f"truncated SSE response {task.key}")
    if finish is None:
        raise ValueError(f"missing finish reason for {task.key}")
    if not isinstance(usage, dict) or not stamps:
        raise ValueError(f"no token timing/usage for {task.key}")
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if (type(prompt) is not int or prompt <= 0 or type(completion) is not int or completion <= 0
            or type(total) is not int or total != prompt + completion):
        raise ValueError(f"invalid reported token totals for {task.key}")
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    # Arcane omits prompt_tokens_details when its prefill observer cannot
    # establish the restored count. Missing is unknown, not an uncached run.
    if type(cached) is not int or not 0 <= cached <= prompt:
        raise ValueError(f"missing or invalid reported cached tokens for {task.key}")
    return dict(data, finish=finish, text="".join(chunks), prompt_tokens=prompt, cached_tokens=cached,
                output_tokens=completion, ttft_ms=1000*(stamps[0]-start),
                itl_ms=1000*(stamps[-1]-stamps[0])/(completion-1) if completion > 1 and len(stamps)>1 else None,
                elapsed_ms=1000*(time.monotonic()-start))

def measure(url, arm, tasks, concurrency, settings, timeout):
    # Synchronized bursts, bounded by slots. No judge CPU time in the interval.
    rows, seconds = [], 0.
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for base in range(0, len(tasks), concurrency):
            group = tasks[base:base+concurrency]
            gate = threading.Barrier(len(group)+1, timeout=10)

            def run(task):
                gate.wait()
                return complete(url, arm, task, settings, timeout, start)

            futures = [pool.submit(run, t) for t in group]
            start = time.monotonic()
            gate.wait()
            rows.extend(f.result() for f in futures)
            seconds += time.monotonic()-start
    for t, row in zip(tasks, rows, strict=True):
        row["error"] = validate(t, row["text"])
    return rows, seconds


FAULT = re.compile(r"Fault response|CAT error|engine reset|GPU hang|coredump|xe .*page fault|reset failed", re.I)


def journal(*flags):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *flags], text=True, timeout=5)


def fault_lines(cursor):
    return [s for s in journal("--after-cursor="+cursor).splitlines() if FAULT.search(s)]


def resident_gib(pid, pci):
    clients = {}
    for fd in Path(f"/proc/{pid}/fdinfo").glob("*"):
        try:
            if not os.readlink(fd.parent.parent/"fd"/fd.name).startswith("/dev/dri/"):
                continue
            lines = fd.read_text()
        except OSError:
            continue
        if pci and pci not in lines:
            continue
        client = re.search(r"drm-client-id:\s*(\d+)", lines)
        cid = client[1] if client else fd.name
        regions = {}
        for region, size, unit in re.findall(r"(drm-resident-(?:vram|local)\d*):\s*(\d+) (\w+)", lines):
            regions[region] = int(size)*{"KiB":1024, "MiB":2**20, "B":1}[unit]
        if regions:
            clients[cid] = max(clients.get(cid, 0), sum(regions.values()))
    return sum(clients.values()) / 2**30 if clients else None


def stop(proc, grace):
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            proc.wait(timeout=5)
    # The listener and workers share our private process group. Check even
    # when a crashed listener has already exited.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        time.sleep(0.5)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    raise RuntimeError("worker survived listener shutdown")


def check_health(h, args, run, log):
    expect_q4 = run["env"].get(Q4) == "1" and args.mode != "lossless"
    run["effective_kv"] = effective_kv(run["requested_kv"], h, log, expect_q4, args.replicas)
    run["kv_evidence"] = "startup override" if "overrides q8_0 with asymmetric Q4 KV" in log else "health"
    run["health"] = {k: h.get(k) for k in ("cards", "mode", "tokenizer", "arch", "kv", "slots", "max_context")}
    if not args.mock_url:
        for key, value in dict(status="ready", slots=run["slots"], mode=args.mode, max_context=args.ctx,
                               cards=";".join(args.cards), ready_replicas=args.replicas).items():
            if h.get(key) != value:
                raise RuntimeError(f"health {key}={h.get(key)!r}, expected {value!r}")


def attach_native_evidence(records, run, cards):
    """Join exactly one native receipt to each completed HTTP request."""
    keys = [row["key"] for row in run["rows"]]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate HTTP request key")
    tokens = {}
    native = []
    for record in records:
        if "key" in record:
            key = record["key"]
            if type(key) is not str or key in tokens:
                raise RuntimeError(f"invalid or duplicate native request key: {key!r}")
            if (set(record) != {"key", "input_ids_sha256", "output_ids", "replica"}
                    or type(record["replica"]) is not int or not 0 <= record["replica"] < len(cards)):
                raise RuntimeError(f"invalid native request receipt: {key!r}")
            tokens[key] = record
        if "native" in record:
            native.append(record["native"])
    if set(tokens) != set(keys):
        raise RuntimeError("missing or unexpected native request keys")
    # The worker emits diagnostics in replica order. A duplicate card must
    # not stand in for the missing diagnostics of another replica.
    if ([probe.get("card") for probe in native] != list(cards)):
        raise RuntimeError("native diagnostic topology mismatch")
    for row in run["rows"]:
        row.update(tokens[row["key"]])
    run["native"] = native


_SECRET_ENV_SEGMENTS = frozenset({
    "TOKEN", "SECRET", "SECRETS", "PASSWORD", "PASSWD", "PASS", "PWD", "PASSPHRASE",
    "AUTH", "AUTHORIZATION", "CREDENTIAL", "CREDENTIALS", "BEARER", "COOKIE", "COOKIES",
    "PRIVATE", "KEY", "APIKEY", "ACCESSKEY", "AUTHTOKEN", "PRIVATEKEY", "JWT", "OAUTH",
    "SIGNING", "HMAC",
})
_SECRET_VALUE_RE = re.compile(r"://[^/\s@]+:[^/\s@]+@|(?i:\bbearer\s+\S+)")


def _is_secret_env_name(name: str) -> bool:
    upper = name.upper()
    if "API_KEY" in upper or "APIKEY" in upper or "PRIVATE_KEY" in upper or "ACCESS_KEY" in upper:
        return True
    parts = [p for p in re.split(r"[^A-Z0-9]+", upper) if p]
    return any(part in _SECRET_ENV_SEGMENTS for part in parts)


def _is_secret_env_value(value: str) -> bool:
    return bool(_SECRET_VALUE_RE.search(value))


@contextmanager
def endpoint(args, run):
    arm = run["arm"]
    if args.mock_url:
        check_health(health(args.mock_url, arm), args, run, "")
        run["native"] = "SKIPPED mock endpoint"
        yield args.mock_url
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(dir=args.out_json.parent) as directory:
        trace, log = Path(directory)/"records", Path(directory)/"stderr"
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-server", str(trace),
               args.profile, str(int(args.smoke)), str(int(args.ring_check)),
               "--engine-bin", str(args.engine_bin), "--model", str(args.model), "--model-name", args.profile,
               "--replica-cards", ";".join(args.cards), "--replicas", str(args.replicas), "--card", args.cards[0],
               "--slots", str(run["slots"]), "--ctx", str(args.ctx), "--mode", args.mode,
               "--kv", run["requested_kv"], "--mtp", "0", "--host", "127.0.0.1", "--port", str(port)]
        env = dict(os.environ, ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1",
                   UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1", B70_HOST_CACHE_MB="256", **run["env"])
        run["inherited_engine_env"] = {
            k: v for k, v in sorted(os.environ.items())
            if (k.startswith("B70_") or k.startswith("INK_")) and k not in run["env"]
            and not _is_secret_env_name(k) and not _is_secret_env_value(v)
        }
        if any(env.get(k) for k in ("ONEAPI_DEVICE_SELECTOR", "SYCL_DEVICE_FILTER", "ZE_AFFINITY_MASK")):
            raise RuntimeError("ambiguous card indices with inherited device filter")
        cursor = journal("-n", "1", "--show-cursor").split("-- cursor: ")[1].strip()
        run["peak_vram_gib"] = dict.fromkeys(args.cards)
        finished = threading.Event()
        errors = []

        def monitor():
            try:
                next_poll = 0
                while not finished.wait(.25):
                    if time.monotonic() >= next_poll:
                        if fault_lines(cursor):
                            raise RuntimeError("kernel reported GPU fault")
                        next_poll = time.monotonic()+1
                    for info in run.get("workers", []):
                        v = resident_gib(info["pid"], info["pci"])
                        card = info["card"]
                        if v is not None:
                            run["peak_vram_gib"][card] = max(run["peak_vram_gib"][card] or 0, v)
            except Exception as exc:
                errors.append(str(exc))
                proc.terminate()

        with log.open("wb") as stderr:
            proc = subprocess.Popen(cmd, env=env, stdout=stderr, stderr=stderr, start_new_session=True)
        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            try:
                deadline = time.monotonic() + (85 if args.smoke else args.timeout)
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        h = health(url, arm)
                        break
                    except OSError:
                        time.sleep(.25)
                else:
                    raise RuntimeError(f"server failed readiness rc={proc.poll()}")
                check_health(h, args, run, log.read_text(errors="replace"))
                workers = [json.loads(line) for line in trace.read_text().splitlines()]
                if sorted(w["card"] for w in workers) != sorted(args.cards):
                    raise RuntimeError("worker topology mismatch")
                run["workers"] = workers
                yield url
                trace.with_suffix(".done").touch()
            finally:
                try:
                    stop(proc, 30 if args.smoke else args.timeout)
                finally:
                    finished.set()
                    watcher.join(timeout=6)
                    run["gpu_faults"] = fault_lines(cursor)
                    run["exit_code"] = proc.returncode
                if run["gpu_faults"] or errors or proc.returncode:
                    raise RuntimeError(f"server rc={proc.returncode}, monitor={errors}, faults={run['gpu_faults']}")
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            attach_native_evidence(records, run, [w["card"] for w in workers])
        except BaseException:
            run["stderr"] = log.read_text(errors="replace")[-6000:]
            print(run["stderr"], file=sys.stderr)
            raise


def summarize(rows, seconds, args):
    good = sum(not r["error"] for r in rows)
    within = sum(not r["error"] and r["ttft_ms"] <= args.slo_ms
                 and (r["output_tokens"] == 1 or (r["itl_ms"] is not None and r["itl_ms"] <= args.itl_slo_ms))
                 for r in rows)
    return dict(n=len(rows), correct=good, wilson95=wilson(good, len(rows)),
                errors=dict(Counter(r["error"] for r in rows if r["error"])),
                ttft_ms=percentiles([r["ttft_ms"] for r in rows]),
                itl_ms=percentiles([r["itl_ms"] for r in rows if r["itl_ms"] is not None]),
                correct_under_slo=within, correct_per_min=60*within/seconds,
                output_tps=sum(r["output_tokens"] for r in rows)/seconds,
                prefill_tps=sum(r["prompt_tokens"]-r["cached_tokens"] for r in rows)/seconds,
                prompt_tokens=percentiles([r["prompt_tokens"] for r in rows]),
                cached_tokens=sum(r["cached_tokens"] for r in rows), seconds=seconds)


def compare(runs, args, exact):
    result = {}
    for family in ("all", *FAMILIES):
        scores = {}
        sets = {}
        for arm in ("A", "B"):
            subset = [r for r in runs if r["arm"] == arm]
            if not subset:
                continue
            rows = {(r["seed"], row["key"]): row for r in subset for row in r["rows"]
                    if family == "all" or row["family"] == family}
            if not rows:
                continue
            sets[arm] = rows
            stats = summarize(list(rows.values()), sum(r["seconds"] for r in subset), args)
            scores[arm] = stats if family == "all" else {
                k: stats[k] for k in ("n", "correct", "wilson95", "errors")}
        if len(sets) == 2:
            a, b = sets["A"], sets["B"]
            scores["paired"] = paired(*({k: not v["error"] for k, v in rows.items()} for rows in (a, b)))
            mock = bool(getattr(args, "mock_url", None))
            for key in a:
                fields = ("request_sha256",)
                if not mock or any(row.get("input_ids_sha256") is not None for row in (a[key], b[key])):
                    fields += ("input_ids_sha256",)
                for field in fields:
                    for row in (a[key], b[key]):
                        value = row.get(field)
                        if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
                            raise ValueError(f"missing or invalid {field} for {key}")
                    if a[key][field] != b[key][field]:
                        raise ValueError(f"unmatched {field} for {key}")
                if type(a[key]["prompt_tokens"]) is not int or type(b[key]["prompt_tokens"]) is not int or a[key]["prompt_tokens"] <= 0:
                    raise ValueError(f"invalid prompt_tokens for {key}")
                if a[key]["prompt_tokens"] != b[key]["prompt_tokens"]:
                    raise ValueError(f"unmatched prompt_tokens for {key}")
            if exact:
                if mock:
                    scores["exact_token_id_check"] = "SKIPPED mock endpoint; no native token-ID evidence"
                    scores["mock_visible_mismatches"] = [k for k in a if a[k]["text"] != b[k]["text"]]
                else:
                    for key in a:
                        for row in (a[key], b[key]):
                            ids = row.get("output_ids")
                            count = row["output_tokens"]
                            if (not isinstance(ids, list) or type(count) is not int or count <= 0
                                    or len(ids) != count or any(type(t) is not int or t < 0 for t in ids)):
                                raise ValueError(f"missing, invalid or incomplete output IDs for {key}")
                    scores["exact_token_id_check"] = "native output IDs"
                    scores["exact_mismatches"] = [k for k in a if a[k]["output_ids"] != b[k]["output_ids"]]
        if scores:
            result[family] = scores
    # Ring replays are additional correctness probes, never timed HTTP work.
    ring = {}
    for arm in ("A", "B"):
        ring[arm] = {(r["seed"], key): item for r in runs if r["arm"] == arm
                     for probe in (r["native"] if isinstance(r.get("native"), list) else [])
                     for key, item in probe.get("ring", {}).items()}
    if any(ring.values()):
        scores = {}
        for arm, items in ring.items():
            if items:
                k = sum(not item["error"] for item in items.values())
                scores[arm] = dict(n=len(items), correct=k, wilson95=wilson(k, len(items)),
                                   errors=dict(Counter(i["error"] for i in items.values() if i["error"])))
        if len(scores) == 2:
            scores["paired"] = paired(*({k: not item["error"] for k, item in items.items()}
                                         for items in ring.values()))
            for key, item in ring["A"].items():
                other = ring["B"][key]
                for row in (item, other):
                    sha = row.get("input_ids_sha256")
                    if type(sha) is not str or not re.fullmatch(r"[0-9a-f]{64}", sha):
                        raise ValueError(f"missing or invalid ring input_ids_sha256 for {key}")
                    sids = row.get("stop_ids")
                    if not isinstance(sids, list) or any(type(t) is not int or t < 0 for t in sids):
                        raise ValueError(f"missing or invalid ring stop_ids for {key}")
                    # Ring replays always retain the initial prediction plus
                    # all fixed decode steps, even after a visible stop.
                    # Matching truncated traces cannot qualify as exact (or
                    # support a scored fixed-horizon answer in another mode).
                    oids = row.get("output_ids")
                    if (not isinstance(oids, list) or len(oids) != RING_OUTPUT_TOKENS
                            or any(type(t) is not int or t < 0 for t in oids)):
                        raise ValueError(f"missing, invalid or incomplete ring output_ids for {key}")
                    boundary, last = row.get("boundary"), row.get("last_position")
                    if (type(boundary) is not int or boundary <= 0 or boundary % RING
                            or type(last) is not int or last != boundary + RING_DECODE_STEPS - 1):
                        raise ValueError(f"invalid ring replay boundary/last_position for {key}")
                if item["input_ids_sha256"] != other["input_ids_sha256"]:
                    raise RuntimeError("ring replay input mismatch")
                if item["boundary"] != other["boundary"]:
                    raise RuntimeError("ring replay boundary mismatch")
                if item.get("position") not in RING_POSITIONS or item["position"] != other.get("position"):
                    raise RuntimeError("ring replay retrieval position mismatch")
                if item["stop_ids"] != other["stop_ids"]:
                    raise RuntimeError("ring replay stop IDs mismatch")
                if exact and item["output_ids"] != other["output_ids"]:
                    scores.setdefault("exact_mismatches", []).append(key)
        result["ring_replay"] = scores
    return result


def identity(path, hash_file=True):
    st = path.stat()
    result = dict(path=str(path), resolved=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    if hash_file:
        with path.open("rb") as f:
            result["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


_PACK_STEMS = ("qwen4", "qwen35", "lfm3", "muse", "other_models", "mla_moe", "inkling2", "nemochonk", "common")
PACK_FILENAMES = tuple(
    f"arcane_{s}.dll" if os.name == "nt" else f"libarcane_{s}.so" for s in _PACK_STEMS
)
QWEN_PACK_LIB = PACK_FILENAMES[0]


def _pack_directory(engine_bin):
    """Resolve the dynamic pack directory like arcane/src/pack_registry.hpp, or None."""
    raw = os.environ.get("B70_PACK_DIR")
    if raw is not None:
        path = Path(raw)
        if not path.is_absolute() or ".." in path.parts:
            raise RuntimeError("B70_PACK_DIR must be an absolute directory without '..'")
        try:
            path = path.resolve(strict=True)
        except OSError as exc:
            raise RuntimeError(f"cannot resolve pack directory {raw}: {exc}") from exc
        if not path.is_dir():
            raise RuntimeError(f"not a pack directory: {path}")
        return path
    path = (engine_bin.resolve().parent / "packs").resolve()
    return path if path.is_dir() else None


def _checked_pack_file(directory, name):
    """Reject direct symlinks and non-regular files; stay directly inside canonical directory."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise RuntimeError(f"invalid pack filename: {name}")
    raw = directory / name
    st = raw.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"symlinks are not allowed directly inside the pack directory: {raw}")
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"expected a regular file directly inside the pack directory: {raw}")
    resolved = raw.resolve()
    if resolved.parent != directory or not resolved.is_file():
        raise RuntimeError(f"expected a regular file directly inside the pack directory: {resolved}")
    return resolved


def _pack_library_names(directory):
    return sorted(name for name in PACK_FILENAMES if (directory / name).exists() or (directory / name).is_symlink())


def _file_contains(path, needle):
    with path.open("rb") as f:
        if os.fstat(f.fileno()).st_size == 0:
            return False
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return data.find(needle) >= 0


def _pack_identities(engine_bin, hash_file=True):
    directory = _pack_directory(engine_bin)
    if directory is None:
        return []
    try:
        manifest = _checked_pack_file(directory, "packs.manifest")
    except FileNotFoundError:
        manifest = None
    libs = [_checked_pack_file(directory, name) for name in _pack_library_names(directory)]
    if manifest is None and not libs:
        return []
    records = [identity(manifest, hash_file)] if manifest is not None else []
    return records + [identity(lib, hash_file) for lib in libs]


def provenance(args):
    files = [args.model]
    if args.model.is_dir():
        files = sorted(p for p in args.model.rglob("*") if p.is_file())
    elif match := re.search(r"-00001-of-(\d+)\.gguf$", args.model.name):
        files = [args.model.with_name(args.model.name.replace("-00001-", f"-{i:05d}-"))
                 for i in range(1, int(match[1])+1)]
    engine = identity(args.engine_bin)
    shards = [identity(p, not args.smoke) for p in files]
    driver = os.getenv("ZE_ENABLE_ALT_DRIVERS")
    return dict(binary=engine, server=identity(ROOT/"serve/universal_server.py"), checkpoint=shards,
                packs=_pack_identities(args.engine_bin),
                model_bytes=sum(p["bytes"] for p in shards), model_path=str(args.model), kernel=platform.release(),
                driver=identity(Path(driver)) if driver and Path(driver).is_file() else "system Level Zero",
                host=platform.node(), tokenizer="native (checkpoint and engine)", host_cache_mb=256)


def check_native(run, tasks, args):
    if args.mock_url:
        return []
    failures = []
    for probe in run["native"]:
        if probe.get("ragged", {}).get("mismatches"):
            failures.append("ragged token mismatch")
        prefix = probe.get("prefix", {})
        if any(prefix.get(k) is False for k in ("continuation_ok", "mode_change_rejected", "round_trip_ok")):
            failures.append("prefix continuation or mode switch failed")
        if prefix.get("cross_mode_restored"):
            failures.append("unexpected cross-mode hit")
        if "cache" in prefix:
            failures.append(prefix["cache"])
        if args.ring_check and probe is run["native"][0]:
            ring_map = probe.get("ring")
            if not ring_map:
                failures.append("missing ring check")
            else:
                seen_positions = set()
                task_by_key = {t.key: t for t in tasks}
                for key, row in ring_map.items():
                    task = task_by_key.get(key)
                    if task is None:
                        failures.append(f"unexpected ring replay key: {key}")
                        row["error"] = "unexpected ring key"
                        continue
                    pos = row.get("position")
                    if pos != task.position:
                        failures.append(f"ring replay retrieval position mismatch: {key}")
                    seen_positions.add(pos)
                    row["error"] = validate(task, row["text"])
                if not getattr(args, "smoke", False) and seen_positions != set(RING_POSITIONS):
                    failures.append(f"incomplete ring replay positions: {sorted(str(p) for p in seen_positions)}")
    return failures


def snapshot_gate(binary):
    """Optional independent #563 CPU check. Never present it as a GPU test."""
    if binary is None:
        return {"status": "SKIPPED process-local snapshots, no #563 CPU gate supplied"}
    binary = binary.resolve()
    receipt = identity(binary)
    check = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    if check.returncode or check.stdout.strip() != "W25Z_INKLING_Q4_WR_OK":
        raise RuntimeError(f"CPU snapshot format gate failed rc={check.returncode} {check.stderr[-1000:]}")
    return dict(status="CPU only, W25Z_INKLING_Q4_WR_OK", binary=receipt)


def campaign(args, report):
    if args.profile == INK:
        report["snapshot_rejection"] = snapshot_gate(args.snapshot_gate_bin)
    if not args.mock_url:
        report["identity"] = provenance(args)
    axes = [WIDE] if args.profile == QWEN else [Q4]
    if args.prefill_fast_ab:
        axes.append(PREFILL)
    for axis in axes:
        if axis == PREFILL and not args.mock_url:
            supported = _file_contains(args.engine_bin, PREFILL.encode())
            if not supported:
                directory = _pack_directory(args.engine_bin)
                if directory is not None:
                    try:
                        lib = _checked_pack_file(directory, QWEN_PACK_LIB)
                    except FileNotFoundError:
                        lib = None
                    if lib is not None:
                        supported = _file_contains(lib, PREFILL.encode())
            if not supported:
                report["failures"].append(f"SKIPPED {PREFILL} absent from binary")
                continue
        for slots in args.slots:
            for length in args.lengths:
                for workload in args.workloads:
                    order = schedule(args.order, args.seed+len(report["cells"]))
                    if args.smoke:
                        order = "AB" if args.mode == "lossless" else ("B" if args.profile == QWEN else "A")
                    concurrency = min(slots * args.replicas, 64, 4*args.tasks_per_cat, args.max_tasks or 64)
                    cell = dict(axis=axis, slots=slots, target=length, workload=workload, order=order,
                                concurrency=concurrency, runs=[])
                    report["cells"].append(cell)
                    for index, arm in enumerate(order):
                        seed = args.seed + index//2
                        tasks = battery(seed, length, workload, args.tasks_per_cat, args.max_tasks)
                        flags = {Q4: str(int(arm == "B"))} if axis == Q4 else {
                            WIDE: "1", PREFILL: "0", axis: str(int(arm == "B"))}
                        run = dict(arm=arm, seed=seed, slots=slots, env=flags,
                                   requested_kv="f16" if args.mode == "lossless" else "q8_0")
                        cell["runs"].append(run)
                        if not args.mock_url:
                            meta = report["identity"]
                            for record in [meta["binary"], meta["server"], *meta["checkpoint"]]:
                                if identity(Path(record["path"]), False) != {k: v for k, v in record.items() if k != "sha256"}:
                                    raise RuntimeError("input changed during campaign: " + record["path"])
                            expected_packs = [{k: v for k, v in r.items() if k != "sha256"} for r in meta.get("packs", [])]
                            if _pack_identities(args.engine_bin, False) != expected_packs:
                                raise RuntimeError("input changed during campaign: packs")
                        print(f"{axis} {arm} slots={slots} target={length} {workload} tasks={len(tasks)}", flush=True)
                        with endpoint(args, run) as url:
                            rows, seconds = measure(url, arm, tasks, concurrency, report["sampler"], args.timeout)
                            run.update(rows=rows, seconds=seconds, metrics=summarize(rows, seconds, args))
                            run["replica_status"] = health(url, arm).get("replica_status")
                        report["failures"].extend(check_native(run, tasks, args))
                    exact = args.mode == "lossless" or args.model.is_dir()
                    cell["scores"] = compare(cell["runs"], args, exact)
                    if any(score.get("exact_mismatches") for score in cell["scores"].values()):
                        report["failures"].append("exact output check failed")
                    if axis == Q4:
                        cell["kv_sequence"] = [r["effective_kv"] for r in cell["runs"]]
                        cell["snapshot_rejection"] = report["snapshot_rejection"]["status"]
                        if not (args.smoke or args.mock_url or exact):
                            # Fresh worker process per arm; confirms a newly spawned Q8
                            # worker starts cold after a Q4 arm (cross-format snapshot
                            # rejection itself is tested by --snapshot-gate-bin).
                            switches = [r for prev, r in zip(cell["runs"], cell["runs"][1:])
                                        if prev["effective_kv"] == "q4" and r["effective_kv"] == "q8_0"]
                            if not switches and args.order == "random":
                                cell["fresh_q8_worker_cold"] = None
                            else:
                                cell["fresh_q8_worker_cold"] = bool(switches) and all(
                                    probe["prefix"].get("cold") == 0 for r in switches for probe in r["native"])
                                if not cell["fresh_q8_worker_cold"]:
                                    report["failures"].append("fresh Q8 worker cold check after Q4 unverified")
                    if not args.mock_url:
                        save(args, report)


def save(args, report):
    runs = [run for c in report["cells"] for run in c["runs"]]
    faults = None
    if runs and all("gpu_faults" in r for r in runs):
        faults = sum(len(r["gpu_faults"]) for r in runs)
    report["TOTAL_NEW_GPU_FAULTS"] = faults
    lines = [f"# {args.profile} · {args.mode} · {report['kind']}", "",
             f"TTFT ≤ {args.slo_ms:g} ms and mean ITL ≤ {args.itl_slo_ms:g} ms. "
             "Rates use burst wall time. Prefill excludes reported cached tokens.",
             f"Cards {','.join(args.cards)}, replicas {args.replicas}, context {args.ctx}. "
             f"TOTAL_NEW_GPU_FAULTS={faults if faults is not None else 'unknown'}.", ""]
    if args.smoke:
        lines += ["Diagnostic only. Short load, without full checkpoint hashing or full matrix qualification.", ""]
    if args.mock_url:
        lines += ["SKIPPED native and device checks on simulated endpoint.", ""]
    if "identity" in report:
        meta = report["identity"]
        lines += [f"Model `{meta['model_path']}` ({meta['model_bytes']} bytes). "
                  f"Binary SHA-256 `{meta['binary']['sha256']}`. Kernel {meta['kernel']}.", ""]
    for c in report["cells"]:
        lines += [f"## {c['axis']} · {c['slots']} slots · ~{c['target']} · {c['workload']} · {c['order']}", ""]
        if "scores" not in c:
            lines.append("Incomplete")
            continue
        lines += ["|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|"
                  "ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|",
                  "|---|---|---|---|---|---|---|---|---|"]
        for arm in ("A", "B"):
            if arm not in c["scores"]["all"]:
                continue
            s = c["scores"]["all"][arm]
            lo, hi = s["wilson95"]
            group = [r for r in c["runs"] if r["arm"] == arm]
            r = group[0]
            peaks = {card: max((run["peak_vram_gib"][card] for run in group
                               if run.get("peak_vram_gib", {}).get(card) is not None), default=None)
                     for card in args.cards}
            def pct(name):
                return "/".join("—" if v is None else f"{v:.2f}" for v in s[name].values())
            lines.append(f"|{arm}|{r['requested_kv']} → {r['effective_kv']}|{s['correct']}/{s['n']} "
                         f"({lo:.1%}–{hi:.1%})|{s['correct_per_min']:.2f}|{pct('ttft_ms')}|{pct('itl_ms')}|"
                         f"{s['output_tps']:.2f}|{s['prefill_tps']:.2f}|{peaks}|")
        if status := c["scores"]["all"].get("exact_token_id_check"):
            mismatches = c["scores"]["all"].get("exact_mismatches")
            lines.append(f"- Exact token-ID check: {status}" +
                         (f"; {len(mismatches)} mismatched requests." if mismatches is not None else "."))
            if "mock_visible_mismatches" in c["scores"]["all"]:
                lines.append(f"- Mock visible-text differences: {len(c['scores']['all']['mock_visible_mismatches'])}; diagnostic only.")
        if "paired" in c["scores"]["all"]:
            lines += ["", "|Family|Both pass|A only|B only|Both fail|McNemar p|", "|---|---|---|---|---|---|"]
            for family, stats in c["scores"].items():
                p = stats["paired"]
                lines.append(f"|{family}|{p['both_pass']}|{p['a_only']}|{p['b_only']}|{p['both_fail']}|{p['mcnemar_p']:.5g}|")
        lines.append("")
        for family, stats in c["scores"].items():
            if family == "all":
                continue
            for arm in ("A", "B"):
                if arm in stats:
                    s = stats[arm]
                    lo, hi = s["wilson95"]
                    lines.append(f"- {family} {arm} {s['correct']}/{s['n']} ({lo:.1%}–{hi:.1%}), errors {s['errors']}")
        if "snapshot_rejection" in c:
            lines.append("- " + c["snapshot_rejection"])
        for run in c["runs"]:
            if isinstance(run.get("native"), list):
                for probe in run["native"]:
                    if info := probe.get("prefix"):
                        lines.append(f"- {run['arm']} card {probe['card']} prefix checks `{info}`")
                    if rag := probe.get("ragged"):
                        lines.append(f"- {run['arm']} card {probe['card']} widths {rag['widths']}, "
                                     f"{len(rag['mismatches'])} differing token IDs.")
                    if ring := probe.get("ring"):
                        coverage = {f"{k}({v.get('position', '?')})": v.get("error", "unvalidated") or "pass"
                                    for k, v in ring.items()}
                        lines.append(f"- {run['arm']} card {probe['card']} ring retrieval positions `{coverage}`.")
        lines.append("")
    lines += ["- "+s for s in report["failures"]]
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    args.out_md.write_text("\n".join(lines)+"\n")


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", required=True, choices=CHECKPOINT)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--engine-bin", type=Path, default=ROOT/"build/b70_engine")
    ap.add_argument("--cards", help="comma-separated physical indices, one per replica")
    ap.add_argument("--replicas", type=int, default=1)
    ap.add_argument("--slots", type=int, nargs="+", choices=(16, 32))
    ap.add_argument("--lengths", type=int, nargs="+", choices=(512, 2048, 4096, 8192))
    ap.add_argument("--workloads", nargs="+", choices=("independent", "shared_prefix"))
    ap.add_argument("--mode", default="balanced", choices=("balanced", "speed", "lossless"))
    ap.add_argument("--order", default="auto", choices=("auto", "abba", "random"))
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--tasks-per-cat", type=int)
    ap.add_argument("--max-tasks", type=int)
    ap.add_argument("--seed", type=int, default=566)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--slo-ms", type=float, default=30000, help="TTFT ceiling")
    ap.add_argument("--itl-slo-ms", type=float, default=100)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--prefill-fast-ab", action="store_true")
    ap.add_argument("--ring-check", action="store_true")
    ap.add_argument("--snapshot-gate-bin", type=Path,
                    help="optional prebuilt Inkling test_w25z_inkling_q4_kv_cpu executable for #563")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mock-url")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    a = ap.parse_args(argv)
    if not a.cards and not a.mock_url:
        ap.error("specify --cards explicitly")
    a.cards = a.cards.split(",") if a.cards else list(map(str, range(a.replicas)))
    if (not all(re.fullmatch("0|[1-9][0-9]*", c) for c in a.cards)
            or len(set(a.cards)) != len(a.cards) or len(a.cards) != a.replicas):
        ap.error("provide one distinct card per replica")
    if a.snapshot_gate_bin and (a.profile != INK or a.mock_url):
        ap.error("snapshot-gate-bin only applies to live Inkling runs")
    if (a.profile == INK and a.prefill_fast_ab) or (a.profile == QWEN and a.ring_check):
        ap.error("prefill-fast-ab is Qwen only, ring-check is Inkling only")
    a.model = a.model or CHECKPOINT[a.profile]
    a.slots = a.slots or [16, 32]
    a.lengths = a.lengths or ([512, 2048, 8192] if a.profile == QWEN else [2048, 4096, 8192])
    a.workloads = a.workloads or ["independent", "shared_prefix"]
    if a.smoke:
        a.slots, a.lengths, a.workloads = a.slots[:1], [512], a.workloads[:1]
        a.tasks_per_cat, a.max_tasks, a.max_tokens = 1, 4, min(96, a.max_tokens)
        a.timeout = min(40, a.timeout)
    if a.tasks_per_cat is None:
        a.tasks_per_cat = 16 if a.replicas > 1 else 10
    if a.ctx is None:
        a.ctx = 2048 if a.smoke else max(8192, max(a.lengths)+2048)
    if (any(x <= 0 or not math.isfinite(x) for x in
            (a.replicas, a.tasks_per_cat, a.max_tokens, a.slo_ms, a.itl_slo_ms, a.timeout))
            or a.max_tasks is not None and a.max_tasks < 1 or not 0 <= a.seed < 2**64
            or a.ctx < max(a.lengths)+a.max_tokens or a.out_json.resolve() == a.out_md.resolve()):
        ap.error("invalid size, seed, SLO, timeout, context or output paths")
    min_ring_tasks = (len(RING_POSITIONS)-1) * len(FAMILIES) + FAMILIES.index("retrieval") + 1
    if (a.ring_check and not a.smoke and
            (a.tasks_per_cat < len(RING_POSITIONS) or a.max_tasks is not None and a.max_tasks < min_ring_tasks)):
        ap.error(f"ring qualification requires early, middle and late retrieval fixtures "
                 f"({len(RING_POSITIONS)} tasks/category, max-tasks >= {min_ring_tasks}); use --smoke for a diagnostic")
    return a


def main(argv=None):
    args = parse(argv)
    for path in (args.out_json, args.out_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(kind=("mock " if args.mock_url else "") + ("smoke" if args.smoke else "ABBA/BAAB" if args.order == "auto" else "ABBA" if args.order == "abba" else "random"),
                  profile=args.profile, mode=args.mode, cards=args.cards, replicas=args.replicas, ctx=args.ctx,
                  tasks_per_cat=args.tasks_per_cat, max_tasks=args.max_tasks, ttft_slo_ms=args.slo_ms,
                  itl_slo_ms=args.itl_slo_ms, schedule="synchronized bursts, fresh server per arm/cell",
                  sampler=dict(model=args.profile, temperature=0, seed=args.seed, max_tokens=args.max_tokens,
                               enable_thinking=False, stream=True, stream_options={"include_usage": True}),
                  cells=[], failures=[], status="running")
    try:
        campaign(args, report)
    except (Exception, KeyboardInterrupt) as exc:
        report["failures"].append(f"{type(exc).__name__} {exc}")
    finally:
        report["status"] = "failed" if report["failures"] else "completed"
        save(args, report)
    for error in report["failures"]:
        print(error, file=sys.stderr)
    print(f"TOTAL_NEW_GPU_FAULTS={report['TOTAL_NEW_GPU_FAULTS']}")
    return int(bool(report["failures"]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--assertions"]:
        sys.exit(assertion_child())
    if sys.argv[1:2] == ["--worker-server"]:
        sys.exit(worker_server(Path(sys.argv[2]), sys.argv[3], bool(int(sys.argv[4])),
                               bool(int(sys.argv[5])), sys.argv[6:]))

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
