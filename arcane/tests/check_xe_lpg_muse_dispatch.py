"""CPU preflight for the experimental Windows Muse companion. No weight uploads or GPU requests."""
import argparse
import os
from pathlib import Path
import subprocess


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("draft", type=Path)
    cli.add_argument("other", type=Path, help="A supported dense non-Muse GGUF")
    cli.add_argument("--projector", type=Path, help="Also check single-sequence Muse vision dispatch")
    args = cli.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
    exe = args.engine.resolve()
    help_text = subprocess.check_output([exe, "--help"], env=env)
    if b"Xe-LPG SIMD" not in help_text or b"1..3" not in help_text:
        raise SystemExit("Expected a Windows Xe-LPG worker with the experimental Muse option")

    def dispatch(name, model, flags, expected=None):
        cmd = [exe, "--print-dispatch", "--model", model, "--ctx", "512", *flags]
        r = subprocess.run(cmd, env=env, capture_output=True, encoding="utf-8", timeout=30)
        if "Loaded " in r.stderr or "[arcane] card=" in r.stderr:
            raise AssertionError(f"Unexpected GPU load in {name}")
        if expected is not None:
            ok = r.returncode == 0 and "DISPATCH " in r.stdout and all(x in r.stdout for x in expected)
        else:
            ok = r.returncode in (1, 2) and "DISPATCH " not in r.stdout and "ERROR" in r.stderr.upper()
        if not ok:
            raise AssertionError(f"{name} rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        print("PASS", name)

    pair = ["--draft", args.draft, "--spec", "2"]
    dispatch("plain", args.target, [], ["kv=f16", "mode=lossless", "lookup=0"])
    dispatch("lookup", args.target, ["--lookup", "2"], ["lookup=2"])
    for k in (1, 2, 3):
        dispatch(f"depth {k}", args.target, ["--draft", args.draft, "--spec", str(k)],
                 [f"spec={k}", "kv=f16", "mode=lossless", args.draft.name, "lookup=0"])
    dispatch("other arch", args.other, pair)
    if args.projector:
        vision = ["--vision", args.projector]
        dispatch("vision", args.target, vision, [args.projector.name, "slots=1", "kv=f16"])
        dispatch("vision server", args.target, [*vision, "--serve"], [args.projector.name, "serve=1"])
        dispatch("vision with draft", args.target, [*vision, *pair])
        dispatch("vision wide", args.target, [*vision, "--slots", "2"])
        dispatch("vision directory", args.target, ["--vision", args.projector.parent])
        dispatch("vision other arch", args.other, vision)
    for name, flags in (
        ("no depth", pair[:2]), ("no draft", pair[2:]), ("too deep", [*pair[:3], "4"]),
        ("incompatible file", ["--draft", args.other, "--spec", "1"]),
        ("dflash directory", ["--dflash", args.draft.parent]),
        ("streaming", [*pair, "--serve"]), ("lookup conflicts", [*pair, "--lookup", "2"]),
        ("MTP", ["--mtp", "1"]), ("quality mode", [*pair, "--mode", "balanced"]),
        ("compressed KV", [*pair, "--kv", "q8_0"]), ("wide", [*pair, "--slots", "2"]),
    ):
        dispatch(name, args.target, flags)


if __name__ == "__main__":
    main()
