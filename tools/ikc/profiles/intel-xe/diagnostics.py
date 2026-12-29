# SPDX-License-Identifier: Apache-2.0
"""Compiler build log evidence."""
import re

_SPILL = (r"\b(?:spill\s+memory\s+used|spill(?:_mem(?:ory)?)?_size|spill_fill(?:_bytes)?|"
          r"spill(?:s)?|spilled(?:\s+around)?)\b\s*[:=]?\s*")
OCLOC_SPILL_RES = [
    re.compile(_SPILL + r"(0x[0-9a-f]+|\d+)\b(?!\.\d)", re.I),
    re.compile(r"\b(\d+)\s+(?:bytes?\s+)?spills?\b", re.I),
]
_OCLLOC_BAD_RE = re.compile(
    r"\b(?:fatal(?:\s+error)?|error)\b\s*:|\bfatal\s+error\b|"
    r"\b[1-9]\d*\s+(?:bytes?\s+)?spills?\b|"
    + _SPILL + r"(?:-\d|true\b|false\b|0*[1-9]\d*\b|0x0*[1-9a-f][0-9a-f]*\b|"
               r"(?!0+\.0+\b)\d+\.\d+)|"
    r"^\s*(?:(?:note|warning):\s*)?spill\s+fill\s+buffer\b|"
    r"\b(?:spilled|spilling)\b(?!\s+(?:around\s+)?0(?![.\w]))", re.I)
_SUCCESS = re.compile(r"(?im)^\s*(?:ocloc[: ]+)?(?:build (?:succeeded|successful|ok)|"
                      r"compilation successful|completed cleanly|(?:ocloc[_ ]?)?exit(?: code)?[:= ]+0)\b")
_FAILURE = re.compile(r"(?im)\b(?:build failed|compilation failed|(?:ocloc[_ ]?)?exit(?: code)?[:= ]+-?[1-9]\d*)\b")


def parse_ocloc_log(text, source):
    hits = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for pat in OCLOC_SPILL_RES:
            for match in pat.finditer(line):
                size = int(match[1], 16 if match[1].lower().startswith("0x") else 10)
                hits.append(dict(source=source, line=lineno, bytes=size, text=line.strip()))
    return hits


def check_log(text, exit_code):
    if exit_code is not None and (type(exit_code) is not int or exit_code != 0):
        return "unsuccessful compiler exit"
    if _FAILURE.search(text) or any(_OCLLOC_BAD_RE.search(line) for line in text.splitlines()):
        return "compiler diagnostic"
    if exit_code is None and not _SUCCESS.search(text):
        return "need a successful build sentinel or --ocloc-exit 0"
    return None
