# SPDX-License-Identifier: Apache-2.0
"""Validation shared by the command line and library entry points."""
from functools import wraps
import json
import math
import os
from pathlib import Path
import shlex


def split_command(raw):
    """Split an external command string while preserving Windows path separators."""
    posix = os.name != "nt"
    parts = shlex.split(raw, posix=posix)
    if not posix:
        cleaned = []
        for token in parts:
            if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
                token = token[1:-1]
            cleaned.append(token)
        parts = cleaned
    if not parts:
        raise ValueError("--cmd is empty")
    return parts


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def read_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    # Also reject overflow in ordinary JSON exponents such as 1e999.
    json.dumps(data, allow_nan=False)
    return data


def number(value, label, *, integer=False, positive=False):
    if (type(value) not in ((int,) if integer else (float, int))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"invalid numeric value for {label}: {value!r}")
    return value


def gate(func):
    @wraps(func)
    def checked(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, OSError, OverflowError, RecursionError) as exc:
            return 1, {"ok": False, "error": str(exc), "errors": [str(exc)]}
    return checked
