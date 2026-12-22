#!/usr/bin/env python3
"""Check a G31 dynamic pack link against standalone packs from the same sources.

Pass all seven original DSOs via the baseline directory. Supply either the
complete set of rebuilt families or only the ones linked for a focused gate.
Always charge the full common DSO to the measured set.
"""
import argparse
from collections import Counter
from pathlib import Path
import re

import arcane_zeinfo as ze

LFM = re.compile(r"_ZTSN3b70(?:27Lfm3SwaRing512GqaAttnKernelILb[01]ELi16ELb1EEE"
                 r"|19Lfm3RopeQkRegKernelILi(?:16ELi4|32ELi8)EEE)")


def read(file):
    rows, images = [], 0
    for section in ze.sections(file.read_bytes()):
        images += 1
        rows.extend(k for k in ze.kernels(section) if k["name"] != "Intel_Symbol_Table_Void_Program")
    counts = Counter(k["name"] for k in rows)
    if not counts or max(counts.values()) != 1:
        raise ValueError(f"{file}: expected a single AOT target with unique kernel names")
    return images, rows


def measure(files, expected=None):
    entries, size, images = {}, 0, 0
    for family, file in files.items():
        n, rows = read(file)
        size += file.stat().st_size
        images += n
        names = entries[family] = {k["name"] for k in rows}
        if expected is None:
            continue
        if names != expected[family]:
            raise ValueError(f"{file}: missing or unexpected kernels: {sorted(names ^ expected[family])[:5]}")
        if family == "lfm3":
            targets = [k for k in rows if LFM.fullmatch(k["name"])]
            if len(targets) != 4 or any(k["spill_bytes"] or k["spill_fill_bytes"] or k["private_bytes"]
                                        or k["thread_buffer"] for k in targets):
                raise ValueError(f"{file}: LFM3 register gate failed: {targets}")
    excess = sum(map(len, entries.values())) - len(set.union(*entries.values()))
    print(f"files={len(files)} bytes={size} images={images} repeated_kernel_names={excess}")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standalone", type=Path)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("families", nargs="*", help="default: all seven families")
    args = parser.parse_args()
    original = {f.stem.removeprefix("libarcane_"): f for f in args.standalone.glob("libarcane_*.so")}
    if len(original) != 7 or "common" in original:
        parser.error("standalone directory must contain the seven original family DSOs")
    families = args.families or list(original)
    if len(set(families)) != len(families) or not set(families) <= original.keys():
        parser.error("expected distinct known family names")
    print("Standalone inventory", end=" ")
    entries = measure(original)
    shared = set()
    seen = set()
    for names in entries.values():
        shared.update(names & seen)
        seen.update(names)
    expected = {f: names - shared for f, names in entries.items()}
    expected["common"] = shared
    if args.families:
        print("Standalone subset", end=" ")
        measure({f: original[f] for f in families})
    print("Rebuilt including common", end=" ")
    measure({f: args.rebuilt / f"libarcane_{f}.so" for f in ["common", *families]}, expected)
    print(f"PACK_IMAGES_PASS common={len(expected['common'])} families={len(families)}/7")


if __name__ == "__main__":
    main()
