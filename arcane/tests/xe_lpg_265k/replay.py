"""Check the recorded IDs and recompute summary rates. No device required."""

import argparse
import csv
import io
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def validate_measurements():
    capture = read("measurements.json")
    assert capture["schema"] == "arcane.windows.xe1.samples.v1"
    assert (
        len({model["model"] for model in capture["models"]})
        == len(capture["models"])
        == 4
    )
    machine = capture["machine"]
    for key, expected in machine["medians"].items():
        values = [value for trial in machine["probe"] for value in trial[key]]
        assert len(values) == 33 and min(values) > 0
        assert statistics.median(values) == expected
    inputs = read("inputs.json")
    for model in capture["models"]:
        runs = model["runs"]
        assert [r["case"] for r in runs] == ["prose", "code", "long"]
        assert len({r["worker"] for r in runs}) == 1
        for row in runs:
            assert (
                row["promptTokens"] > 0 and row["promptMs"] > 0 and row["decodeMs"] > 0
            )
            assert row["elapsedMs"] >= row["firstTokenMs"] > 0
            assert row["context"] == 32768 and row["decodeSteps"] == 63
            assert row["outputTokens"] == len(row["ids"]) == 64
            if row["arch"] == "qwen4exp":
                assert len(inputs[row["case"]]) == row["promptTokens"]
        pooled = 126000 / sum(r["decodeMs"] for r in runs[:2])
        held = 63000 / runs[2]["decodeMs"]
        print(
            model["model"],
            f"{pooled:.2f} estimated, {held:.2f} held out, {100 * (pooled / held - 1):+.2f}%",
        )
    (q,) = [m for m in capture["models"] if m["model"] == "Qwen/Qwen4-35B-A3B"]
    return {row["case"]: row for row in q["runs"]}


def lookup(executable, reference):
    inputs = read("inputs.json")
    trace = ""
    for name, tokens in inputs.items():
        trace += (
            " ".join(map(str, [name, len(tokens), *tokens, *reference[name]["ids"]]))
            + "\n"
        )
    for n in (2, 3, 4):
        for cap in (2, 3, 5, 7):
            result = subprocess.run(
                [executable, str(n), str(cap)],
                input=trace,
                text=True,
                check=True,
                capture_output=True,
                timeout=15,
            )
            rows = list(csv.DictReader(io.StringIO(result.stdout)))
            for arm in ("latest", "left4"):
                points = [r for r in rows if r["arm"] == arm]
                assert len(points) == len(inputs)
                counts = [
                    sum(int(r[field]) for r in points)
                    for field in ("steps", "eligible", "matched")
                ]
                assert counts == {2: [186, 10, 3], 3: [186, 2, 1], 4: [186, 1, 0]}[n]
                print(n, cap, arm, *counts)


def schedules():
    ref = validate_measurements()
    test = read("schedules.json")
    assert test["schema"] == "arcane.windows.xe1.schedules.v1"
    screens = {
        "fixed-dimensions": ("candidate", ["fixed"]),
        "expert-order": ("sorted-candidate", ["sorted-1", "sorted-2", "sorted-3"]),
        "full-tiles": ("full-candidate", ["tiles"]),
        "combined": ("combined", ["both"]),
    }
    expected = {(e, p) for e in screens for p in ("long", "code")} - {
        ("expert-order", "code")
    }
    for group in test["comparisons"]:
        experiment, prompt = group["experiment"], group["prompt"]
        expected.remove((experiment, prompt))
        build, arms = screens[experiment]
        audit = test["offline"][build]
        assert audit["device"] == "arl-s" and not audit["failures"]
        assert (
            audit["compiled"]
            == {
                "candidate": 58,
                "sorted-candidate": 57,
                "full-candidate": 56,
                "combined": 59,
            }[build]
        )
        rows = group["samples"]
        order = [r["arm"] for r in rows]
        assert order == ["control", *arms, *reversed(arms), "control"]
        baseline = None
        for arm in dict.fromkeys(order):
            runs = [r for r in rows if r["arm"] == arm]
            assert len(runs) == 2
            for sample in runs:
                gold = ref[group["prompt"]]
                prior = experiment == "fixed-dimensions" and arm == "control"
                assert sample["worker"] == (
                    gold["worker"] if prior else audit["exe_sha256"]
                )
                assert sample["case"] == prompt and sample["arch"] == gold["arch"]
                assert sample["ids"] == gold["ids"]
                assert sample["elapsedMs"] >= sample["firstTokenMs"] > 0
                assert min(sample["promptMs"], sample["decodeMs"]) > 0
                assert sample["promptTokens"] == gold["promptTokens"]
                assert sample["decodeSteps"] == 63 and sample["context"] == 32768
            rate = (
                1000
                * sum(r["promptTokens"] for r in runs)
                / sum(r["promptMs"] for r in runs)
            )
            decode = 126000 / sum(r["decodeMs"] for r in runs)
            elapsed = statistics.mean(r["elapsedMs"] for r in runs)
            if baseline is None:
                baseline = rate, decode, elapsed
            print(
                group["experiment"],
                group["prompt"],
                arm,
                f"prompt {rate:.2f} ({100 * (rate / baseline[0] - 1):+.2f}%)",
                f"decode {decode:.2f} ({100 * (decode / baseline[1] - 1):+.2f}%)",
                f"feed to DONE {elapsed:.1f} ms ({100 * (elapsed / baseline[2] - 1):+.2f}%)",
            )

    assert not expected, expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lookup", type=Path, help="Compiled replay_prompt_lookup executable"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    if args.lookup:
        lookup(args.lookup.resolve(strict=True), validate_measurements())
    else:
        schedules()
