#!/usr/bin/env python3
"""Independent P512 timings and text checks for the Arcane native worker suite.

P512 is always the first request. The first pair also checks deterministic
repeats and short answers, including retrieval near the tested context limit.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time

import verify_arcane_lossless_suite as suite
from arcane_probe import check_health, check_idle, journal_cursor
from verify_dsv41_row_cone import SOURCE

SOURCES = ("README.md", "arcane/README.md", "docs/host-stability-and-fault-diagnosis.md")
CHECKS = {
    "determinism": ("Write two paragraphs about the changing colour of the sky over a full day. "
                    "Explain the physics for a high school class."),
    "arithmetic": "What is 17 times 23? Reply with the integer alone, without punctuation.",
    "copy": "Repeat exactly the following string. Return just the string without quotes or a code fence.\nViolet-C7-051",
    "json": ('Return a single JSON object with exactly two fields. The field "city" must be the string "Oslo". '
             'The field "days" must be the integer 7. Do not include a code fence or explanation.'),
}
EXPECTED = {"arithmetic": "391", "copy": "Violet-C7-051", "json": {"city": "Oslo", "days": 7}, "needle": "Cedar-7159"}
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
          "required": ["city", "days"], "additionalProperties": False}
NOTE = ("Independent checks with fresh workers in serial, assisted, assisted, serial order. "
        "P512 is a 512-token chat using a repository excerpt. Time to the first generated ID "
        "includes prefill and the generation command, excluding tokenization and load. "
        "The first pair also runs 8 repeats (up to 64 tokens each), plus greedy arithmetic, "
        "copy, JSON and long retrieval tests capped at 512. Text checks use the final answer only. "
        "IDs include natural stops in SHA-256 digests. No restored prompt tokens. "
        "load_gib is the aggregate engine estimate. resident_kib is an end-of-run snapshot, null when unavailable.")


def source_words():
    docs = [subprocess.check_output(["git", "show", f"{SOURCE}:{name}"], cwd=suite.ROOT) for name in SOURCES]
    return b"\n".join(docs).decode("utf-8").split()


def fit(words, length, encode, needle=False):
    """Keep whole words, varying the introduction and excerpt boundary to match each tokenizer.

    A single word can cost many tokens (a URL is 24 in DeepSeek's tokenizer), so
    the count can jump past the target for every introduction. Only then does the
    excerpt start a few words later. Earlier matches are unchanged.
    """
    def render(start, n, intro):
        part = words[start:start + n]
        if needle:
            k = n // 3
            body = " ".join(part[:k]) + "\n\nShipping record 81271. Delivery code Cedar-7159.\n\n"
            body += " ".join(part[k:])
            task = "Which delivery code belongs to shipping record 81271? Reply with only the exact code."
        else:
            body = " ".join(part)
            task = "Summarize the key ideas of this excerpt in plain language in two paragraphs."
        return intro + "\n\n" + body + "\n\n" + task

    for start in range(0, min(64, len(words) - 1)):
        for intro in ("Read the following notes.", "Notes", "Here is an excerpt.", "Read this excerpt carefully.",
                      "Please consider the following notes.", "An excerpt from the lab documentation follows."):
            lo, hi = 1, min(len(words) - start, length)
            while lo <= hi:
                mid = (lo + hi) // 2
                text = render(start, mid, intro)
                ids = encode(text)
                if len(ids) == length:
                    return text, ids
                if len(ids) > length:
                    hi = mid - 1
                else:
                    lo = mid + 1
    raise ValueError(f"Could not form a natural {length}-token chat")


def visible(arch, text):
    if arch == "muse-glimmer":
        split = suite.server_module().MuseStreamSplitter()
        answer = split.push(text)[1] + split.flush()[1]
    else:
        answer = text
    return answer.strip()


def correct(key, answer):
    if key == "json":
        try:
            pairs = json.loads(answer, object_pairs_hook=list)
            return (isinstance(pairs, list) and len(pairs) == 2 and all(type(p) is tuple for p in pairs)
                    and dict(pairs) == EXPECTED[key] and type(dict(pairs)["days"]) is int)
        except (KeyError, ValueError, TypeError):
            return False
    return answer == EXPECTED[key]


def cases(arm):
    tests = [("p512", 32)]
    if arm.endswith("1"):
        tests.extend([("determinism", 64)] * 8)
        tests.extend((key, suite.CAP) for key in EXPECTED)
    return tests


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def schema_stops(ready, model, stops):
    """Match the server's schema path, including checkpoints with a distinct EOT."""
    eot = next((int(x[4:]) for x in ready.split() if x.startswith("eot=")), -1)
    if eot < 0:
        eot = suite.server_module()._checkpoint_eot_id(model)
    return [*stops, eot] if eot >= 0 and eot not in stops else list(stops)


def audit(report):
    """Recheck framing, counts, arrival times, repeat identities and visible answers offline."""
    suite.check_campaign(report)
    layout = report["arch"]
    schema = SCHEMA if layout == "deepseek41" else None
    if (report["protocol"] != NOTE or report["quality_sha256"] != suite.sha_file(__file__)
            or report["source_revision"] != SOURCE or list(report["sources"]) != list(SOURCES)
            or report["checks"] != CHECKS or report["expected"] != EXPECTED or report["schema"] != schema):
        raise ValueError("Unexpected text checks or source identity")
    baseline, passed = {}, True
    extra = report.get("schema_stops", [])
    if schema and (extra[:len(report["stops"])] != report["stops"] or len(extra) > len(report["stops"]) + 1
                   or len(extra) != len(set(extra)) or any(type(i) is not int or not 0 <= i < suite.VOCAB[layout]
                                                         for i in extra)):
        raise ValueError("Unexpected schema stops")
    for run in report["runs"]:
        for row, (key, limit) in zip(run["rows"], cases(run["arm"]), strict=True):
            suite.check_observations(row, limit)
            n = row["prompt_tokens"]
            stops = extra if row["constrained"] else report["stops"]
            if (row["test"] != key or row["limit"] != limit or not 0 < n <= report["ctx"] - limit
                    or (key in ("p512", "determinism") and row["completion_tokens"] == 0)
                    or (key == "p512" and n != 512) or (key == "needle" and n != report["ctx"] - suite.CAP)
                    or row["constrained"] != (key == "json" and schema is not None)
                    or row["json_complete"] is not row["constrained"]
                    or max(row["output_ids"]) >= suite.VOCAB[layout]
                    or any(t in stops for t in row["output_ids"][:row["completion_tokens"]])
                    or (row["stop_id"] is not None and row["stop_id"] not in stops)
                    or any(not re.fullmatch("[0-9a-f]{64}", row[field]) for field in ("input_sha256", "prompt_sha256"))
                    or (key in CHECKS and row["prompt_sha256"] != digest(CHECKS[key]))):
                raise ValueError(f"Invalid quality case {key}")
            signature = (n, row["prompt_sha256"], suite.signature(row))
            if signature != baseline.setdefault(key, signature):
                raise ValueError(f"Prompt or response mismatch for {key}")
            if key in EXPECTED:
                if not re.fullmatch("[0-9a-f]{64}", row["answer_sha256"]):
                    raise ValueError("Missing answer digest")
                if row["passed"] is True:
                    if not correct(key, row["answer"]) or digest(row["answer"]) != row["answer_sha256"]:
                        raise ValueError("Incorrect answer marked correct")
                elif row["passed"] is False:
                    passed = False
                else:
                    raise ValueError("Missing answer verdict")
    if report["passed"] is not passed:
        raise ValueError("Incorrect overall quality status")
    return passed


def run(args):
    check_idle()
    cursor = journal_cursor()
    report, paths, env = suite.configuration(args)
    report.update(protocol=NOTE, source_revision=SOURCE, sources=SOURCES, quality_sha256=suite.sha_file(__file__),
                  checks=CHECKS, expected=EXPECTED, schema=SCHEMA if args.arch == "deepseek41" else None)
    words, frames, baseline = source_words(), {}, {}
    args.output.mkdir(parents=True)
    out = args.output / "report.json"
    for arm in suite.ARMS:
        assisted = arm.startswith("assisted")
        launch = suite.flags(report, assisted)
        cmd = [args.engine, *(paths.get(k, k) for k in launch[:-1])]
        log = args.output / f"{arm}.log"
        print(time.strftime("%H:%M:%S"), args.arch, args.cards, arm, flush=True)
        with suite.TimedWorker(cmd, env, log, cursor) as w:
            suite.check_ready(w.ready, report, assisted)
            rows = []
            run = dict(arm=arm, ready=w.ready, load_s=w.load_s, rows=rows, args=launch)
            report["runs"].append(run)

            def encode(text):
                ids, stops = suite.server_input(w, args.arch, text)
                if not stops or stops != report.setdefault("stops", stops):
                    raise ValueError("Stop set changed")
                return ids

            for key, limit in cases(arm):
                if key not in frames:
                    if key in CHECKS:
                        frames[key] = (CHECKS[key], encode(CHECKS[key]))
                    else:
                        n = 512 if key == "p512" else report["ctx"] - suite.CAP
                        frames[key] = fit(words, n, encode, key == "needle")
                text, ids = frames[key]
                if ids != encode(text):
                    raise ValueError(f"Tokenization changed for {key}")
                constrained = key == "json" and report["schema"] is not None
                stops = report["stops"]
                if constrained:
                    stops = schema_stops(w.ready, args.model, stops)
                    if report.setdefault("schema_stops", stops) != stops:
                        raise ValueError("Schema stops changed")
                    w.command("R")
                    w.command("J schema_hex " + json.dumps(SCHEMA).encode().hex() +
                              " stops=" + ",".join(map(str, stops)))
                result = suite.request(w, ids, stops, limit=limit, constrained=constrained)
                result["match"] = suite.signature(result) == baseline.setdefault(key, suite.signature(result))
                row = dict(test=key, prompt_sha256=digest(text), limit=limit, constrained=constrained, **result)
                rows.append(row)
                # Preserve the actual IDs on the first discrepancy before aborting.
                suite.save(out, report)
                suite.check_observations(result, limit)
                if constrained:
                    w.command("R")
                    w.command("J reset")
                if key in EXPECTED:
                    output = result["output_ids"][:result["completion_tokens"]]
                    decoded = w.command("D " + " ".join(map(str, output)), "@@HEX ")
                    answer = visible(args.arch, bytes.fromhex(decoded[6:]).decode())
                    row["passed"] = correct(key, answer)
                    row["answer_sha256"] = digest(answer)
                    if row["passed"]:
                        row["answer"] = answer
                    else:
                        (args.output / f"{arm}_{key}.txt").write_text(answer)
                suite.save(out, report)
                print(time.strftime("%H:%M:%S"), arm, key, row["prompt_tokens"], row["completion_tokens"],
                      row["match"], row.get("passed", ""), flush=True)
            resident = suite.device_memory(w.proc.pid)
        run["log_sha256"] = suite.sha_file(log)
        run["memory"] = suite.memory_report(log, resident, report["cards"])
        run.update(suite.dispatch(log, report, assisted))
        suite.check_dispatch(run, report, assisted)
        suite.save(out, report)
    check_health(cursor)
    check_idle()
    report["new_gpu_faults"] = 0
    report["passed"] = all(row.get("passed", True) and row["match"] for run in report["runs"] for row in run["rows"])
    suite.save(out, report)
    return audit(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    suite.live_options(parser)
    parser.add_argument("--check-only", type=Path, help="Check a report in the measured source checkout offline")
    args = parser.parse_args()
    if args.check_only:
        passed = audit(json.loads(args.check_only.read_text()))
    else:
        if not all((args.model, args.draft, args.output, args.cards, args.arch)):
            parser.error("Specify --arch, --model, --draft, --cards and --output")
        passed = run(args)
    print("QUALITY_PASS" if passed else "QUALITY_HOLD")
    # An offline check certifies the record, even when a live answer was held.
    # Malformed or inconsistent reports raise in audit() above.
    raise SystemExit(0 if passed or args.check_only else 1)
