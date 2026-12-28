"""Check that a Windows Xe-LPG hook does not alter G31 host preprocessing or device code.

In a oneAPI x64 shell, capture once before editing and once after. BuildDir is a
configured Windows G31 CMake tree with compile_commands.json. Use clean, separate
output directories. The compare step emits hashes and never launches a device.
Make sycl-post-link and llvm-spirv available on PATH (oneAPI bin/compiler).
For other_models_tu.cpp keep SOURCE_DATE_EPOCH constant across captures. If unset,
the tool supplies zero for this unit to freeze its dense checkpoint tag.

    python check_xe_lpg_g31_isolation.py capture BuildDir before muse_tu.cpp
    python check_xe_lpg_g31_isolation.py capture BuildDir after muse_tu.cpp
    python check_xe_lpg_g31_isolation.py compare before after

This compares one translation unit. It cannot substitute for hardware checks if
the translation unit, compile flags, other objects or runtime behavior change.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def digest(path):
    with path.open("rb") as f:
        if path.stat().st_size == 0:
            raise ValueError(f"Empty compiler output {path}")
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture(build, out, unit):
    build = build.resolve()
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    if "B70_AOT_TARGET:STRING=intel_gpu_bmg_g31" not in cache or not any(
        s.lower() in ("b70_xe_lpg:bool=off", "b70_xe_lpg:bool=false", "b70_xe_lpg:bool=0") for s in cache
    ):
        raise ValueError("Expected a configured Windows G31 build")
    commands = json.loads((build / "compile_commands.json").read_text())
    [row] = [r for r in commands if Path(r["file"]).name == unit and "b70_engine.dir" in r["command"]]
    flags, sep, _ = row["command"].partition(" /Fo")
    if not sep or "-DB70_XE_LPG" in flags or "intel_gpu_bmg_g31" not in flags:
        raise ValueError("Expected the Intel G31 CMake compile command")
    src = Path(row["file"]).resolve(strict=True)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "flags.txt").write_text(flags + "\n" + unit + "\n")
    env = os.environ.copy()
    if unit == "other_models_tu.cpp":
        # The dense checkpoint tag embeds __DATE__ and __TIME__. Freeze the
        # compiler clock for this comparison only, never in a runtime build.
        env.setdefault("SOURCE_DATE_EPOCH", "0")
    for part, options in [("prep", "/EP"), ("device", '-fsycl-device-only /c /Fo"device.bc"')]:
        with (out / (part + ".out")).open("wb") as log, (out / (part + ".err")).open("wb") as err:
            subprocess.run(f'{flags} {options} "{src}"', cwd=out, stdout=log, stderr=err, env=env, check=True)
    for name in ("flags.txt", "prep.out", "device.bc"):
        print(name, digest(out / name))


def split(source, tmp):
    subprocess.run(["sycl-post-link", "--split=source", "--properties", "--symbols", "-o",
                    "split.files", str(source / "device.bc")], cwd=tmp, check=True)
    table = (tmp / "split.files").read_text().splitlines()
    if len(table) < 2 or table[0] != "[Code|Properties|Symbols]":
        raise ValueError("Missing or unexpected module table")
    return table


def compare(before, after):
    if digest(before / "flags.txt") != digest(after / "flags.txt"):
        raise ValueError("Different units or compile flags")
    if digest(before / "prep.out") != digest(after / "prep.out"):
        raise ValueError("G31 preprocessed output changed")
    print("Host preprocessing identical", digest(before / "prep.out"))
    if digest(before / "device.bc") == digest(after / "device.bc"):
        print("Device bitcode identical", digest(before / "device.bc"))
        return
    # Only the actual SPIR-V, properties and exported symbols are compared if
    # the intermediate bitcode differs. Do not strip instructions or metadata.
    with TemporaryDirectory() as first, TemporaryDirectory() as second:
        a, b = Path(first), Path(second)
        rows = split(before, a)
        if rows != split(after, b):
            raise ValueError("G31 image tables changed")
        for row in rows[1:]:
            bc, prop, sym = row.split("|")
            for item in (prop, sym):
                if (a / item).read_bytes() != (b / item).read_bytes():
                    raise ValueError(f"{item} changed")
            if digest(a / bc) == digest(b / bc):
                print(bc, "identical", digest(a / bc))
                continue
            for folder in (a, b):
                subprocess.run(["llvm-spirv", "--spirv-ext=+all", bc, "-o", bc + ".spv"],
                               cwd=folder, check=True)
            if digest(a / (bc + ".spv")) != digest(b / (bc + ".spv")):
                raise ValueError(f"{bc} generated different SPIR-V")
            print(bc, "intermediate differs, SPIR-V identical", digest(a / (bc + ".spv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    cap = modes.add_parser("capture")
    cap.add_argument("build", type=Path)
    cap.add_argument("output", type=Path)
    cap.add_argument("unit", choices=["b70_engine.cpp", "muse_tu.cpp", "other_models_tu.cpp"])
    check = modes.add_parser("compare")
    check.add_argument("before", type=Path)
    check.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.build, args.output, args.unit)
    else:
        compare(args.before.resolve(), args.after.resolve())


if __name__ == "__main__":
    main()
