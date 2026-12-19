#!/usr/bin/env python3
"""Smoke-test the CLI launch plan and both HTTP chat paths. No timing claims."""
import argparse
import concurrent.futures as futures
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

from arcane_probe import check_health, check_idle, journal_cursor
import verify_arcane_lossless_suite as suite

PROMPT = "What is six times seven? Reply only with the two digits."


def chat_content(lines):
    """Require the terminal event as well as all visible text."""
    content, finished, done = [], False, False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if done:
            raise ValueError("Extra event after stream termination")
        if data == b"[DONE]":
            done = True
            continue
        for choice in json.loads(data)["choices"]:
            if finished:
                raise ValueError("Output after finish reason")
            content.append(choice["delta"].get("content") or "")
            if choice.get("finish_reason") is not None:
                if choice["finish_reason"] != "stop":
                    raise ValueError("Unexpected finish reason")
                finished = True
    if not done or not finished:
        raise ValueError("Missing terminal stop or [DONE] event")
    return "".join(content)


def call(url, body=None):
    payload = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120 if body else 2) as response:
        if body and body["stream"]:
            return chat_content(response)
        result = json.load(response)
        if not body:
            return result
        choice, = result["choices"]
        if choice["finish_reason"] != "stop":
            raise ValueError("Expected a natural stop")
        return choice["message"]["content"]


def card_options(arch, cards):
    # The DeepSeek planner always passes a rank list, even on one GPU.
    ranks = ",".join(map(str, cards)) if arch == "deepseek41" or len(cards) > 1 else None
    return ("--card", str(cards[0])), ("--cards", ranks)


def launch(args, port):
    # Use the source planner and its tokenizer helper selection.
    sys.path.insert(0, str(suite.ROOT / "cli"))
    try:
        from b70_cli import catalog, planner
    finally:
        sys.path.pop(0)
    os.environ["B70_UNIVERSAL_ENGINE_BIN"] = str(args.engine.resolve())
    entry = catalog.resolve_model(str(args.model.resolve()))
    if entry.architecture != args.arch:
        raise ValueError("Architecture mismatch")
    cards = list(map(int, args.cards.split(",")))
    muse = args.arch == "muse-glimmer"
    opts = planner.LaunchOptions(cards=cards, port=port, quality="lossless", ctx=suite.CONTEXT[args.arch],
                                 draft=str(args.draft.resolve()), spec=None if muse else 5,
                                 ple=str(args.ple.resolve()) if args.ple else None, embed_host=args.offload,
                                 moe_host_gb="auto" if args.offload else None, xeh=None if muse else "off")
    plan = planner.build_launch_plan(entry, opts, free_cards=cards)
    cmd = plan.command
    helper = args.engine.resolve().with_name("arcane_tokenizer")
    for flag, want in (("--engine-bin", str(args.engine.resolve())), ("--host", "127.0.0.1"),
                       ("--port", str(port)), ("--spec", "3" if muse else "5"),
                       ("--model", str(args.model.resolve())), ("--model-name", entry.id),
                       ("--draft", str(args.draft.resolve())), ("--mode", "lossless"), ("--kv", "f16"),
                       ("--tokhelper", "native"), ("--native-tokenizer-helper", str(helper)),
                       ("--ple", str(args.ple.resolve()) if args.ple else None),
                       ("--moe-host-gb", "auto" if args.offload else None),
                       ("--xeh", None if muse else "off"), ("--ctx", str(opts.ctx)),
                       *card_options(args.arch, cards)):
        if cmd.count(flag) != int(want is not None) or (want is not None and cmd[cmd.index(flag) + 1] != want):
            raise ValueError(f"Unexpected launch option {flag}")
    if cmd.count("--embed-host") != int(args.offload):
        raise ValueError("Wrong embedding placement")
    return entry.id, plan, helper


def expected_health(report):
    kind = "dflash2" if report["arch"] == "muse-glimmer" else "dspark"
    return dict(status="ready", model=report["model_name"], arch=report["arch"], mode="lossless",
                kv="f16", tp=len(report["cards"]), max_context=report["ctx"],
                cards=",".join(map(str, report["cards"])), slots=1, draft=report["draft"],
                spec=kind, mtp=report["depth"], observed_spec_kind=kind, observed_spec_depth=report["depth"],
                tokenizer="native-cpu")


def audit(report):
    suite.check_config(report)
    suite.check_weights(report)
    if report["model_name"] != Path(report["model"]).stem.lower().replace("_", "-"):
        raise ValueError("HTTP model name differs from the local GGUF")
    expected = expected_health(report)
    answers = [dict(stream=stream, text="42", finish_reason="stop") for stream in (False, True)]
    if (report["health"] != expected or report["after_chat"] != expected or report["answers"] != answers
            or report["new_gpu_faults"] != 0 or report["environment"] != suite.ENV or report["prompt"] != PROMPT
            or report["verifier_sha256"] != suite.sha_file(__file__) or report["script_sha256"] != suite.scripts()
            or not re.fullmatch("[0-9a-f]{40}", report["source_head"])
            or any(not re.fullmatch("[0-9a-f]{64}", report[k])
                   for k in ("engine_sha256", "tokenizer_sha256", "log_sha256"))):
        raise ValueError("Invalid assisted HTTP check")


def run(args):
    check_idle()
    cursor = journal_cursor()
    report, _, _ = suite.configuration(args)
    report.pop("runs")
    report.update(prompt=PROMPT, answers=[], verifier_sha256=suite.sha_file(__file__))
    args.output.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    model_name, plan, helper = launch(args, port)
    report.update(model_name=model_name, tokenizer_sha256=suite.sha_file(helper))
    url = f"http://127.0.0.1:{port}"
    log = args.output / "server.log"
    check_health(cursor)
    with log.open("x") as f:
        proc = subprocess.Popen(plan.command, cwd=plan.cwd, env=suite.worker_env(plan.env),
                                stdout=f, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 240
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early, see {log}")
                check_health(cursor)
                try:
                    health = call(url + "/health")
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.5)
                    continue
                break
            expected = expected_health(report)
            observed = report["health"] = {k: health.get(k) for k in expected}
            if observed != expected:
                raise ValueError(f"Unexpected worker health {observed}")
            print("HEALTH", observed, flush=True)
            pool = futures.ThreadPoolExecutor(max_workers=1)
            try:
                for stream in (False, True):
                    body = dict(model=model_name, messages=[dict(role="user", content=PROMPT)], stream=stream,
                                max_tokens=256, temperature=0, reasoning_effort=report["effort"])
                    reply = pool.submit(call, url + "/v1/chat/completions", body)
                    while not reply.done():
                        check_health(cursor)
                        futures.wait([reply], timeout=2)
                    answer = reply.result().strip()
                    if answer != "42":
                        raise ValueError(f"Incorrect visible answer (stream={stream})")
                    report["answers"].append(dict(stream=stream, text=answer, finish_reason="stop"))
                health = call(url + "/health")
                report["after_chat"] = {k: health.get(k) for k in expected}
                if report["after_chat"] != expected or suite.sha_file(helper) != report["tokenizer_sha256"]:
                    raise ValueError("Tokenizer or server health changed")
            finally:
                # On a fault the server must stop before waiting for a blocked HTTP read.
                pool.shutdown(wait=False, cancel_futures=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=60)
    check_health(cursor)
    check_idle()
    report.update(new_gpu_faults=0, log_sha256=suite.sha_file(log))
    audit(report)
    suite.save(args.output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", type=Path, help="Audit a saved record offline in the measured checkout")
    suite.live_options(parser)
    args = parser.parse_args()
    if args.check_only:
        audit(json.loads(args.check_only.read_text()))
    else:
        if not all((args.arch, args.model, args.draft, args.cards, args.output)):
            parser.error("Specify --arch, --model, --draft, --cards and --output")
        run(args)
    print("LOSSLESS_HTTP_PASS")
