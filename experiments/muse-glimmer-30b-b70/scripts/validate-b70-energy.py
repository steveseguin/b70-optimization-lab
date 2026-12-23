#!/usr/bin/env python3
"""Validate the raw JSONL written by sample-b70-telemetry.py, not wall power.

Use --bdf for each GPU in the run. Card and package energy are different
counter domains: the totals are separate and must never be added together.
A zero delta is valid; a missing, backward or stale counter interval is not.
The JSON report retains individual endpoints and withholds a domain's capture
total if any expected GPU or interval is invalid. Exit 1 for incomplete card
energy (package energy is optional), 2 for an unreadable or malformed file.
"""

import argparse
import json
import math
from pathlib import Path
import re
import sys

DOMAINS = ("energy_card_uj", "energy_pkg_uj")
BDF = re.compile(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\Z")


def finite_number(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max and math.isfinite(value)


def card_index(record):
    cards = record.get("cards")
    if not isinstance(cards, list):
        return None
    result = {}
    for row in cards:
        bdf = row.get("bdf") if isinstance(row, dict) else None
        if not isinstance(bdf, str) or not BDF.fullmatch(bdf) or bdf.lower() in result:
            return None
        result[bdf.lower()] = row
    return result


def interval(previous, sample, expected, max_gap_ms):
    start_ms, stop_ms = previous.get("elapsed_ms"), sample.get("elapsed_ms")
    start_cards, stop_cards = card_index(previous), card_index(sample)
    window_status = "ok"
    if not finite_number(start_ms) or not finite_number(stop_ms) or start_ms < 0 or stop_ms <= start_ms:
        window_status = "non_increasing_or_invalid_time"
    elif stop_ms - start_ms > max_gap_ms:
        window_status = "sample_gap"
    elif start_cards is None or stop_cards is None or set(start_cards) != expected or set(stop_cards) != expected:
        window_status = "sample_card_set_mismatch"

    domains = {}
    for name in DOMAINS:
        rows = []
        for bdf in sorted(expected):
            start = (start_cards or {}).get(bdf, {}).get(name)
            stop = (stop_cards or {}).get(bdf, {}).get(name)
            status = window_status
            if status == "ok":
                if start is None or stop is None:
                    status = "missing_counter"
                elif type(start) is not int or type(stop) is not int or min(start, stop) < 0:
                    status = "invalid_counter"
                elif stop < start:
                    status = "counter_went_backwards"
            rows.append({"bdf": bdf, "start_uj": start, "end_uj": stop, "status": status,
                         "delta_uj": stop - start if status == "ok" else None})
        total = None if any(r["status"] != "ok" for r in rows) else sum(r["delta_uj"] for r in rows)
        domains[name] = {"total_uj": total, "cards": rows}
    return {"start_ms": start_ms, "end_ms": stop_ms, "domains": domains}


def validate(records, bdfs, max_gap_ms=None):
    if not bdfs or any(not isinstance(b, str) or not BDF.fullmatch(b) for b in bdfs):
        raise ValueError("supply valid expected PCI addresses with --bdf")
    expected = {b.lower() for b in bdfs}
    if len(expected) != len(bdfs):
        raise ValueError("duplicate expected PCI address")
    if not records or not isinstance(records[0], dict) or records[0].get("kind") != "metadata":
        raise ValueError("expected a metadata record first")
    metadata = records[0]
    if set(card_index(metadata) or {}) != expected:
        raise ValueError("metadata card list does not match expected PCI addresses")
    cadence = metadata.get("interval_ms")
    if not finite_number(cadence) or cadence <= 0:
        raise ValueError("metadata interval_ms must be positive and finite")
    if max_gap_ms is None:
        max_gap_ms = cadence * 3
    if not finite_number(max_gap_ms) or max_gap_ms <= 0:
        raise ValueError("--max-gap-ms must be positive and finite")

    samples = records[1:]
    if any(not isinstance(row, dict) or row.get("kind") != "sample" for row in samples):
        raise ValueError("expected only sample records after metadata")
    intervals = [interval(a, b, expected, max_gap_ms) for a, b in zip(samples, samples[1:])]
    summary = {}
    for name in DOMAINS:
        valid = [row["domains"][name]["total_uj"] for row in intervals
                 if row["domains"][name]["total_uj"] is not None]
        complete = bool(intervals) and len(valid) == len(intervals)
        summary[name] = {"total_uj": sum(valid) if complete else None, "valid_intervals": len(valid)}
    return {"source": "B70 sysfs counters (auxiliary, not wall energy)", "bdfs": sorted(expected),
            "max_gap_ms": max_gap_ms, "samples": len(samples), "intervals": intervals, "summary": summary}


def parse_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def read_records(path):
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                records.append(json.loads(line, parse_float=parse_float, parse_constant=parse_float))
            except ValueError as error:
                raise ValueError(f"line {line_no}: {error}") from error
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL from sample-b70-telemetry.py")
    parser.add_argument("--bdf", action="append", required=True, help="expected PCI address; repeat per card")
    parser.add_argument("--max-gap-ms", type=float, help="discard longer gaps (default: 3× sampler interval)")
    args = parser.parse_args()
    try:
        report = validate(read_records(args.input), args.bdf, args.max_gap_ms)
    except (ValueError, OSError) as error:
        print(f"Invalid B70 telemetry: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False))
    return 0 if report["summary"]["energy_card_uj"]["total_uj"] is not None else 1


if __name__ == "__main__":
    sys.exit(main())
