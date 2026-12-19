"""Score two single-B70 diagnostic runs of screen.cpp, choosing schedules on the first only."""

import argparse
import json
import math
from pathlib import Path


# Each tuple gives output rows per subgroup, subgroups per workgroup,
# token splits and activation layout. M3 splits three ways, M4 two.
def variants(m):
    s = 3 if m == 3 else 2
    return ["current"] + [
        f"R{r} WG{groups} S{split} {layout}"
        for r, groups, split, layout in (
            (1, 8, 1, "raw"),
            (2, 8, 1, "raw"),
            (1, 2, 1, "raw"),
            (2, 2, 1, "raw"),
            (1, 4 * s, s, "raw"),
            (2, 4 * s, s, "raw"),
            (1, s, s, "raw"),
            (2, s, s, "raw"),
            (1, 8, 1, "sums"),
            (2, 8, 1, "sums"),
            (1, 8, 1, "transpose"),
            (2, 8, 1, "transpose"),
            (2, 4 * s, s, "transpose"),
            (1, 4 * s, s, "transpose"),
            (1, 4, 1, "raw"),
            (2, 4, 1, "raw"),
        )
    ]


def read(path):
    text = path.read_text()
    if text.count("VERIFY_SCREEN_PASS") != 1:
        raise ValueError(f"Incomplete screen {path}")
    rows = {}
    for line in text.splitlines():
        if not line.startswith("VERIFY "):
            continue
        _, name, n, k, m, checked, *us = line.split()
        n, k, m, checked = map(int, (n, k, m, checked))
        times = list(map(float, us))
        shards = {
            "ffn_gate": 19968,
            "ffn_down": 6656,
            "attn_q": 4096,
            "attn_k": 256,
            "attn_output": 6656,
            "output": 202048,
        }[name]
        copies = 2 if name == "ffn_gate" and n in (5120, 4864) else shards // n
        full = {"ffn_down": 19968, "attn_output": 4096}.get(name, 6656)
        if (
            k != full
            or checked != copies * n * m * 16
            or len(times) != len(variants(m))
            or not all(0 < t and math.isfinite(t) for t in times)
            or (name, n, m) in rows
        ):
            raise ValueError(f"Incorrect output for {name} {n} {m}")
        rows[name, n, m] = dict(matrix=name, n=n, k=k, m=m, compared=checked, us=times)
    if len(rows) != 32:
        raise ValueError(f"Expected 32 cases, got {len(rows)}")
    return rows


def choose(times):
    best = min(times)
    # Prefer plain workgroup changes to a new input layout or split if effectively tied.
    order = (1, 2, 3, 4, 15, 16, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
    return next((i for i in order if times[i] <= best * 1.02 and times[i] <= times[0] * 0.97), 0)


def diagnostics(rows, picks, m, tp):
    def projected(control):
        def cost(name, n):
            key = (name, n, m)
            return rows[key]["us"][0 if control else picks[key]]

        ff = (5120, 4864) if tp == 4 else (19968 // tp,)
        layer = (
            2 * max(cost("ffn_gate", n) for n in ff)
            + cost("ffn_down", 6656 // tp)
            + 2 * cost("attn_q", 4096 // tp)
            + 2 * cost("attn_k", max(128, 256 // tp))
            + cost("attn_output", 6656 // tp)
        )
        return layer * 52 + cost("output", 202048)

    before, after = projected(True), projected(False)
    return dict(
        control_us=round(before, 4),
        candidate_us=round(after, 4),
        reduction_pct=round(100 * (1 - after / before), 3),
    )


def score(first, second):
    if first.keys() != second.keys():
        raise ValueError("Different projection sets")
    for row in first.values():
        row["pick"] = choose(row["us"])
    picks = {key: r["pick"] for key, r in first.items()}
    weights = []
    for m in (4, 3):
        for tp in (1, 2, 4):
            a, b = (diagnostics(rows, picks, m, tp) for rows in (first, second))
            print("M", m, "TP", tp, "savings (%)", a["reduction_pct"], b["reduction_pct"])
            weights.append(dict(m=m, tp=tp, selection=a, recheck=b))
    return dict(
        variants={str(m): variants(m) for m in (4, 3)},
        rows=list(first.values()),
        recheck=list(second.values()),
        weighted=weights,
        compared_per_run=sum(r["compared"] for r in first.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="8 alternating rounds")
    parser.add_argument("second", type=Path, help="10 alternating rounds, same executable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.first.samefile(args.second):
        raise ValueError("Need two independent runs")
    report = score(read(args.first), read(args.second))
    print("Comparisons per run", report["compared_per_run"])
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
