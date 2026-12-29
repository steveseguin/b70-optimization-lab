"""Analyze four fresh Windows Xe-LPG runs. A run, not an individual launch, is the unit of replication."""
import csv
import math
from collections import defaultdict
from pathlib import Path
import statistics
import sys


def load(path):
    raw = path.read_bytes()
    rows = csv.DictReader(raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig").splitlines())
    groups = defaultdict(dict)
    for row in rows:
        key = row["tensor"].split(".")[2], int(row["N"]), int(row["K"]), int(row["M"])
        step = int(row["step"])
        if step in groups[key] or row["arm"] not in ("base", "R2"):
            raise ValueError(row)
        groups[key][step] = row
    if len(groups) != 36 or any(set(g) != set(range(-2, 48)) for g in groups.values()):
        raise ValueError(f"Incomplete timings in {path}")
    return groups


def summary(paths):
    if len(paths) != 4 or len(set(paths)) != 4:
        raise ValueError("Pass four separate probe CSVs")
    trials = [load(path) for path in paths]
    for key in trials[0]:
        ratios, first, retained = [], [], []
        for run in trials:
            rows = run[key]
            first_use = {rows[i]["arm"]: float(rows[i]["device_us"]) for i in (-2, -1)}
            if min(first_use.values()) > 0:
                first.append(first_use["base"] / first_use["R2"])
            logs = []
            for start in range(0, 48, 4):
                block = [rows[i] for i in range(start, start+4)]
                arms = [r["arm"] for r in block]
                if arms != arms[::-1] or len(set(arms)) != 2 or len({r["calls"] for r in block}) != 1:
                    raise ValueError("not matched ABBA/BAAB")
                times = [float(r["device_us"]) for r in block]
                if min(times) <= 0:
                    continue
                logs.append(sum((1 if arm == "base" else -1) * math.log(t)
                                for arm, t in zip(arms, times)) / 2)
            if len(logs) < 10:
                raise ValueError(f"Too many invalid hardware timers for {key}")
            ratios.append(statistics.mean(logs))
            retained.append(len(logs))
        mean = statistics.mean(ratios)
        half = 3.182446305 * statistics.stdev(ratios) / math.sqrt(4)
        yield (*key, sum(retained), len(first), round(statistics.median(first), 5) if first else "",
               *[round(math.exp(x), 5) for x in (mean, mean-half, mean+half)])


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["tensor", "N", "K", "M", "blocks", "first_runs", "median_first_ratio", "ratio", "lo95", "hi95"])
    out.writerows(summary([Path(arg).resolve() for arg in sys.argv[1:]]))
