"""Check or replay the 265K Gemma Q8_0 Windows prefill comparison."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GOLD = json.loads((ROOT / "measurements.json").read_bytes())["models"]
MODELS = ("google/gemma-4-E4B-it", "google/gemma-4-12B-it")


def cases():
    for name in MODELS:
        model = next(m for m in GOLD if m["model"] == name)
        for case in ("code", "long"):
            ref = next(r for r in model["runs"] if r["case"] == case)
            yield name, ref


def replay(args):
    from measure import measure

    engines = {
        "A": args.stock.resolve(strict=True),
        "B": args.tiled.resolve(strict=True),
    }
    models = dict(
        zip(MODELS, (args.e4b.resolve(strict=True), args.g12b.resolve(strict=True)))
    )
    for name, model in models.items():
        reference = next(m for m in GOLD if m["model"] == name)
        if model.stat().st_size != reference["firstFileBytes"]:
            raise ValueError(f"Expected the reference Q8_0 GGUF size for {name}")
    audit = json.loads(engines["B"].with_name("images.json").read_bytes())
    if (
        audit["exe_sha256"] != hashlib.sha256(engines["B"].read_bytes()).hexdigest()
        or audit["device"] != "arl-s"
        or audit["failures"]
        or audit["list_only"]
        or audit["compiled"] != 2
        or len(audit["selected"]) != 2
        or any(i["returncode"] or i["matrix"] for i in audit["selected"])
        or not all(
            any(
                f"gemma_xe14TileILi8ELi{rows}ELi4E" in s
                for i in audit["selected"]
                for s in i["names"]
            )
            for rows in (2, 4)
        )
    ):
        raise ValueError("Expected offline arl-s audit of both Gemma tile images")
    args.output.mkdir(exist_ok=False)
    result = []
    for name, ref in cases():
        for arm in "ABBA":
            err = args.output / f"{len(result):02d}-{arm}.err"
            row = measure(engines[arm], models[name], ref["case"], err, limit=32)
            if ("tiled prefill enabled" in err.read_text(errors="replace")) != (
                arm == "B"
            ):
                raise ValueError(f"Unexpected profile in {err}")
            if row["ids"] != ref["ids"][:32]:
                raise ValueError(f"Token drift in {err}")
            result.append(dict(**row, arm=arm, model=name))
    path = args.output / "gemma_tiles.json"
    path.write_bytes((json.dumps(result, indent=2) + "\n").encode("utf8"))
    return path


def check(path):
    runs = json.loads(path.read_bytes())
    workers = {}
    for name, ref in cases():
        block, runs = runs[:4], runs[4:]
        if "".join(r["arm"] for r in block) != "ABBA":
            raise ValueError("Expected stock, tiled, tiled, stock")
        for r in block:
            if (
                r["worker"] != workers.setdefault(r["arm"], r["worker"])
                or r["model"] != name
                or r["arch"] != "gemma4"
                or r["context"] != 32768
                or r["case"] != ref["case"]
                or r["promptTokens"] != ref["promptTokens"]
                or r["ids"] != ref["ids"][:32]
                or r["outputTokens"] != 32
                or r["decodeSteps"] != 31
                or not (0 < r["promptMs"] <= r["firstTokenMs"] <= r["elapsedMs"])
                or not (0 < r["decodeMs"] < r["elapsedMs"])
            ):
                raise ValueError((name, ref["case"], r["arm"]))
        stock, tiled = block[::3], block[1:3]
        print(name, ref["case"], "prompt tok/s, decode tok/s, TTFT s, elapsed s")
        for group in (stock, tiled):
            prompt = 2000 * ref["promptTokens"] / sum(r["promptMs"] for r in group)
            decode = 2000 * 31 / sum(r["decodeMs"] for r in group)
            ttft = sum(r["firstTokenMs"] for r in group) / 2000
            elapsed = sum(r["elapsedMs"] for r in group) / 2000
            print(
                f"  {group[0]['arm']} {prompt:.2f} {decode:.2f} {ttft:.3f} {elapsed:.3f}"
            )
        for metric in ("promptMs", "elapsedMs"):
            if not all(b[metric] < a[metric] for a, b in zip(stock, tiled)):
                print("  no consistent improvement in", metric)
    if runs or workers["A"] == workers["B"]:
        raise ValueError("Expected 16 runs with distinct workers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    verify = mode.add_parser("check")
    verify.add_argument("path", type=Path, nargs="?", default=ROOT / "gemma_tiles.json")
    live = mode.add_parser("replay")
    for arg in ("stock", "tiled", "e4b", "g12b", "output"):
        live.add_argument(arg, type=Path)
    args = parser.parse_args()
    check(replay(args) if args.mode == "replay" else args.path)
