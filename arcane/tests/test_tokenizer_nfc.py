#!/usr/bin/env python3
"""Compile and verify the CPU-only Unicode NFC primitive.

Optional: --ucd /path/to/Unicode-15.1-NormalizationTest.txt runs the Unicode
conformance data from https://www.unicode.org/Public/15.1.0/ucd/NormalizationTest.txt.
No network calls, model files, or GPU required.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import tempfile
import unicodedata

INCLUDE = Path(__file__).resolve().parents[1] / "include"
LOADERS = INCLUDE / "loaders"
UCD_SHA256 = "871238e37e3be0696ec2bd0891119a041b052da1a84485eda05a5438724b223e"
UCD_PROPS_SHA256 = "8875dccee2bc1a7c1fe568a3b502a9e78c9e0495afd96b6568b4294d0ed1f7e1"
SOURCE = r"""
#include "tokenizer_nfc.hpp"
#include <iostream>
#include <sstream>
#include <string>
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream words(line);
        std::vector<uint32_t> in;
        uint32_t n;
        while (words >> std::hex >> n) in.push_back(n);
        const auto nfc = b70::nfc::normalize(in);
        if (std::all_of(in.begin(), in.end(), b70::nfc::stable_starter) && nfc != in) {
            std::cerr << "unsafe NFC fast path\n";
            return 1;
        }
        for (uint32_t cp : nfc) std::cout << std::hex << cp << ' ';
        std::cout << '\n';
    }
}
"""


def official_rows(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != UCD_SHA256:
        raise SystemExit("expected the pinned Unicode 15.1.0 normalization test file")
    for line in raw.decode("utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line or line.startswith("@"):
            continue
        c1, c2, c3, c4, c5 = [
            tuple(int(cp, 16) for cp in column.split()) for column in line.split(";")[:5]
        ]
        # UAX #15 conformance relations for NFC.
        yield from ((c1, c2), (c2, c2), (c3, c2), (c4, c4), (c5, c4))


def check_quick_check(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != UCD_PROPS_SHA256:
        raise SystemExit("expected the pinned Unicode 15.1.0 DerivedNormalizationProps.txt")
    header = (LOADERS / "tokenizer_nfc_data.hpp").read_text(encoding="ascii")
    ranges = header.split("Range not_stable_starters[] = {", 1)[1].split("};", 1)[0]
    held = {cp for lo, hi in re.findall(r"{0x([\dA-F]+), 0x([\dA-F]+)}", ranges)
            for cp in range(int(lo, 16), int(hi, 16) + 1)}
    nfc_no_maybe = set()
    for row in raw.decode("utf-8").splitlines():
        fields = list(map(str.strip, row.partition("#")[0].split(";")))
        if len(fields) != 3 or fields[1] != "NFC_QC" or fields[2] not in {"N", "M"}:
            continue
        start, _, end = fields[0].partition("..")
        nfc_no_maybe.update(range(int(start, 16), int(end or start, 16) + 1))
    assert nfc_no_maybe <= held
    if unicodedata.unidata_version == "15.0.0":
        assert all(cp in held for cp in range(0x110000) if unicodedata.combining(chr(cp)))
    print(f"Fast path rejects all {len(nfc_no_maybe)} official NFC_QC No/Maybe scalars")


def local_rows():
    for lhs, rhs in (
        ("", ""), ("hello\x00world", "hello\x00world"),
        ("cafe\u0301", "café"), ("e\u0301", "é"),
        ("A\u030a\u0301", "Ǻ"), ("A\u0305\u030a", "A\u0305\u030a"),
        ("\u0315\u0300x", "\u0300\u0315x"),
        ("\u0344", "\u0308\u0301"), ("\u212B", "Å"),
        ("\u1100\u1161\u11A8", "각"), ("가\u11A8", "각"),
        ("한", "한"), ("ﬁ Ａ", "ﬁ Ａ"),
        ("🙂e\u0301漢", "🙂é漢"),
    ):
        yield tuple(map(ord, lhs)), tuple(map(ord, rhs))
    # The oracle's normalization data must match the generator version.
    if unicodedata.unidata_version == "15.0.0":
        rng = random.Random(282)
        atoms = "aAen ÅéñÅﬁ\u0315\u0301\u0344\u0300\u0327\u0305가\u1100\u1161\u11A8🙂漢"
        for i in range(400):
            lhs = "".join(rng.choices(atoms, k=1 + i % 99))
            yield tuple(map(ord, lhs)), tuple(map(ord, unicodedata.normalize("NFC", lhs)))
        # Long non-starter run at the beginning of the input.
        lhs = "\u0315\u0300" * 4096
        yield tuple(map(ord, lhs)), tuple(map(ord, unicodedata.normalize("NFC", lhs)))


def check(binary, cases):
    request = "".join(" ".join(f"{cp:x}" for cp in lhs) + "\n" for lhs, _ in cases)
    res = subprocess.run([str(binary)], input=request, text=True, capture_output=True,
                         check=True, timeout=90)
    for index, (rec, (lhs, rhs)) in enumerate(zip(res.stdout.splitlines(), cases, strict=True)):
        got = tuple(int(cp, 16) for cp in rec.split())
        if got != rhs:
            raise AssertionError(f"row {index}: NFC({lhs!r}) was {got!r}; expected {rhs!r}")
    return len(cases)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ucd", type=Path)
    ap.add_argument("--props", type=Path, help="optional official Unicode 15.1 DerivedNormalizationProps.txt")
    args = ap.parse_args()
    if args.props:
        check_quick_check(args.props)
    with tempfile.TemporaryDirectory() as td:
        src, binary = (Path(td) / name for name in ("probe.cpp", "probe"))
        src.write_text(SOURCE, encoding="ascii")
        subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-O2",
                        *shlex.split(os.environ.get("CXXFLAGS", "")),
                        "-I", str(LOADERS), "-I", str(INCLUDE / "runtime"),
                        str(src), "-o", str(binary)], check=True, timeout=90)
        print(f"Local NFC cases: {check(binary, list(local_rows()))}")
        if args.ucd:
            print(f"Unicode 15.1 conformance comparisons: {check(binary, list(official_rows(args.ucd)))}")


if __name__ == "__main__":
    main()
