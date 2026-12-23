#!/usr/bin/env python3
"""Strict JSON answer gate for paired prefill quality checks (#619).

Scores strict parse/schema/value compliance separately from loose retrieval
(field/needle presence) and final-content hashing. Pure stdlib, CPU only, and
never executes model output. Fences are rejected unless the caller explicitly
sets ``allow_single_fence=True`` for a prompt that sanctions a single Markdown
fence.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Sequence

if __package__:
    from .qualify_wide_tasks import reject_constant, unique_object
else:
    try:
        from qualify_wide_tasks import reject_constant, unique_object
    except ImportError:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from qualify_wide_tasks import reject_constant, unique_object

_SINGLE_FENCE_RE = re.compile(r"```(?:json)?[ \t]*\r?\n([\s\S]+?)\r?\n```", re.I)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def _has_unclosed_think(text: str) -> bool:
    depth = 0
    pos = 0
    while True:
        o = text.find(_THINK_OPEN, pos)
        c = text.find(_THINK_CLOSE, pos)
        if o == -1 and c == -1:
            return depth > 0
        if o != -1 and (c == -1 or o < c):
            depth += 1
            pos = o + len(_THINK_OPEN)
        else:
            if depth > 0:
                depth -= 1
            pos = c + len(_THINK_CLOSE)


def extract_final_content(text: str) -> tuple[str, str | None]:
    """Strip leading (possibly nested) ``<think>...</think>`` block(s).

    Preserves the remaining suffix verbatim without stripping surrounding
    whitespace unless it preceded a consumed ``<think>`` block.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    pos, n = 0, len(text)
    while True:
        scan = pos
        while scan < n and text[scan].isspace():
            scan += 1
        if not text.startswith(_THINK_OPEN, scan):
            break
        depth = 1
        cur = scan + len(_THINK_OPEN)
        while depth > 0:
            next_open = text.find(_THINK_OPEN, cur)
            next_close = text.find(_THINK_CLOSE, cur)
            if next_close == -1:
                return "", "unclosed_think"
            if next_open != -1 and next_open < next_close:
                depth += 1
                cur = next_open + len(_THINK_OPEN)
            else:
                depth -= 1
                cur = next_close + len(_THINK_CLOSE)
        pos = cur
    return text[pos:], None


def _has_schema_error(actual, expected) -> bool:
    if type(actual) is not type(expected):
        return True
    if isinstance(actual, float) and not math.isfinite(actual):
        return True
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            return True
        return any(_has_schema_error(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return True
        return any(_has_schema_error(a, e) for a, e in zip(actual, expected))
    return False


def _values_match(actual, expected) -> bool:
    if isinstance(expected, dict):
        return all(_values_match(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        return all(_values_match(a, e) for a, e in zip(actual, expected))
    return bool(actual == expected)


def _check_schema_and_value(actual, expected) -> str | None:
    """Return ``schema`` (structure/keys/types anywhere) before ``wrong_value``."""
    if _has_schema_error(actual, expected):
        return "schema"
    return None if _values_match(actual, expected) else "wrong_value"


def _result(error_class: str | None, retrieval_pass: bool, final_content: str,
            raw_sha256: str, allow_single_fence: bool) -> dict:
    return {
        "strict_pass": error_class is None,
        "error_class": error_class,
        "retrieval_pass": retrieval_pass,
        "final_content": final_content,
        "content_sha256": _sha256_text(final_content),
        "raw_sha256": raw_sha256,
        "allow_single_fence": allow_single_fence,
    }


def validate_json_answer(text: str, expected: dict, *, allow_single_fence: bool = False,
                         retrieval_needles: Sequence[str] = ()) -> dict:
    """Validate one model answer strictly against ``expected`` (a dict).

    ``retrieval_pass`` reports loose needle presence in the post-``</think>``
    content: all needles must appear as substrings, and when no needles are
    given it defaults to ``True`` (unless thinking was left unclosed, where no
    final content exists and it is ``False``).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if isinstance(retrieval_needles, (str, bytes)):
        raise TypeError("retrieval_needles must be a sequence of needles, not str/bytes")
    raw_sha256 = _sha256_text(text)
    final_raw, err = extract_final_content(text)
    if err is not None:
        return _result(err, False, "", raw_sha256, allow_single_fence)

    # Preserve the exact post-thought suffix verbatim for hashing and reporting.
    # Only RFC 8259 JSON whitespace (' ', '\t', '\n', '\r') is trimmed for parsing
    # and sanctioned single-fence detection; non-JSON whitespace stays on payload
    # and fails strict parsing.
    final_content = final_raw
    retrieval_pass = (all(str(n) in final_content for n in retrieval_needles)
                      if retrieval_needles else True)

    payload = final_content.strip(" \t\n\r")
    error_class = None
    if payload.startswith("```"):
        if not allow_single_fence:
            error_class = "json_parse"
        else:
            match = _SINGLE_FENCE_RE.fullmatch(payload)
            if match is None or "```" in match.group(1):
                error_class = "fence_format"
            else:
                payload = match.group(1)

    if error_class is None:
        try:
            obj = json.loads(payload, object_pairs_hook=unique_object,
                             parse_constant=reject_constant)
        except ValueError as exc:
            msg = str(exc)
            if msg == "duplicate key":
                error_class = "duplicate_key"
            elif msg in ("NaN", "Infinity", "-Infinity"):
                error_class = "nonfinite_constant"
            elif _has_unclosed_think(final_content):
                return _result("unclosed_think", False, "", raw_sha256, allow_single_fence)
            elif allow_single_fence and "```" in final_content:
                error_class = "fence_format"
            else:
                error_class = "json_parse"
        except RecursionError:
            error_class = "json_parse"
        else:
            error_class = _check_schema_and_value(obj, expected)

    return _result(error_class, retrieval_pass, final_content, raw_sha256,
                   allow_single_fence)


def summarize_paired_arms(cases: Sequence[dict]) -> dict:
    """Aggregate paired ``arm0`` (legacy) vs ``arm1`` (new) validator results."""
    summary = {
        "total": len(cases),
        "both_pass": 0,
        "new_only_fail": 0,
        "legacy_only_fail": 0,
        "both_fail": 0,
        "strict_pass_0": 0,
        "strict_pass_1": 0,
        "retrieval_pass_0": 0,
        "retrieval_pass_1": 0,
        "exact_hash_matches": 0,
    }
    per_case = []
    for case in cases:
        a0, a1 = case["arm0"], case["arm1"]
        p0, p1 = bool(a0["strict_pass"]), bool(a1["strict_pass"])
        r0, r1 = bool(a0["retrieval_pass"]), bool(a1["retrieval_pass"])
        same_hash = a0["content_sha256"] == a1["content_sha256"]
        if p0 and p1:
            summary["both_pass"] += 1
        elif p0 and not p1:
            summary["new_only_fail"] += 1
        elif not p0 and p1:
            summary["legacy_only_fail"] += 1
        else:
            summary["both_fail"] += 1
        summary["strict_pass_0"] += int(p0)
        summary["strict_pass_1"] += int(p1)
        summary["retrieval_pass_0"] += int(r0)
        summary["retrieval_pass_1"] += int(r1)
        summary["exact_hash_matches"] += int(same_hash)
        per_case.append({
            "name": case["name"],
            "strict_pass_0": p0,
            "strict_pass_1": p1,
            "error_class_0": a0["error_class"],
            "error_class_1": a1["error_class"],
            "retrieval_pass_0": r0,
            "retrieval_pass_1": r1,
            "exact_hash_match": same_hash,
        })
    summary["per_case"] = per_case
    return summary
