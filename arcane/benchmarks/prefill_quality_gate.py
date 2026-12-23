#!/usr/bin/env python3
"""Strict JSON answer gate for paired prefill quality checks (#619).

Scores strict parse/schema/value compliance separately from loose retrieval
(field/needle presence) and final-content hashing. Pure stdlib, CPU only, and
never executes model output. Fences are rejected unless the caller explicitly
sets ``allow_single_fence=True`` for a prompt that sanctions a single Markdown
fence. Token assembly for ``b70_engine --serve`` prefill/generation replies is
pinned separately in ``assemble_generated_tokens`` and ``parse_g_transcript``
(#627).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Iterable, Sequence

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


def assemble_generated_tokens(gen_ids: Sequence[int], *, mode: str,
                              first_tok: int | None = None,
                              prepend_first_tok: bool = False) -> list[int]:
    """Return the native ``G <n>`` token sequence without prepending or deduping.

    Engine contract verified in ``arcane/tools/b70_engine.cpp`` (``F``, ``WC``
    and ``G`` handlers):

    - ``F <ids...>`` sets ``pending_tok = eng.prefill(toks)`` and replies
      ``@@FED <count> <pending_tok> <ms> ...`` (``first_tok`` is field index 2).
    - ``WC <slot> <pos0> <compute_logits> <tok,tok,...>`` replies
      ``@@WCOK <next> <ms>`` (``first_tok`` is field index 1). Only ``slot == 0``
      updates ``pending_tok`` (to ``next``); with ``compute_logits == 0``,
      ``next`` is ``-1`` and ``pending_tok`` becomes ``-1`` on slot 0.
    - ``G <n>`` on BOTH ``"flat"`` (``F`` -> ``G``) and ``"wc"`` (slot-0 ``WC``
      with logits -> ``G``) consumes ``pending_tok`` as ``cur``. When
      ``first_tok >= 0`` and ``max_gen >= 1``, ``G`` emits ``pending_tok`` itself
      as the **first ``@@TOK``** (or ``@@EOS <pending_tok>`` instead if it is a
      stop token, producing zero ``@@TOK`` lines and ``@@DONE 0``). With
      ``first_tok == -1``, ``G`` emits zero ``@@TOK`` lines.

    Therefore ``gen_ids`` (the native non-negative IDs from ``@@TOK`` lines)
    already contains ``first_tok`` at ``gen_ids[0]`` whenever a non-stop first
    token was generated. This helper returns ``list(gen_ids)`` unchanged in both
    modes — never prepending ``first_tok`` and never stripping/deduping genuine
    repeated tokens.

    Raises ``ValueError`` on protocol violations instead of silently repairing:
    ``prepend_first_tok=True`` (the Wave-26U ``nt`` prepend bug), ``mode`` not in
    ``{"flat", "wc"}``, ``first_tok`` mismatching ``gen_ids[0]`` for non-empty
    ``gen_ids``, non-empty ``gen_ids`` when ``first_tok == -1``, or invalid token
    IDs. An empty ``gen_ids`` with ``first_tok >= 0`` is valid (immediate
    ``@@EOS`` stop or ``G 0``).
    """
    if mode not in ("flat", "wc"):
        raise ValueError(f"mode must be 'flat' or 'wc', got {mode!r}")
    if prepend_first_tok:
        raise ValueError(
            "prepending first_tok is forbidden in both 'flat' and 'wc' modes: "
            "G <n> already emits pending_tok (from @@FED/@@WCOK) as its first "
            "@@TOK, so prepending duplicates it (#627)"
        )
    ids = list(gen_ids)
    for tok in ids:
        if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
            raise ValueError(
                f"native @@TOK IDs must be non-negative ints (stop tokens use @@EOS), got {tok!r}"
            )
    if first_tok is None:
        return ids
    if isinstance(first_tok, bool) or not isinstance(first_tok, int) or first_tok < -1:
        raise ValueError(f"first_tok must be None, -1, or a non-negative int, got {first_tok!r}")
    if first_tok == -1:
        if ids:
            raise ValueError(
                "first_tok is -1 (no pending prediction in @@FED/@@WCOK), so G emits "
                f"no @@TOK tokens, but received {len(ids)} token IDs"
            )
        return ids
    if ids and ids[0] != first_tok:
        raise ValueError(
            f"first_tok {first_tok} does not match gen_ids[0] {ids[0]} in {mode!r} mode: "
            "G already emits pending_tok as the first @@TOK. Check for dropped tokens or "
            "a corrupted stream; never strip/prepend tokens to repair output."
        )
    return ids


def parse_g_transcript(lines: Iterable[str], *, mode: str,
                       first_tok: int | None = None) -> list[int]:
    """Parse one ``G`` reply from ``b70_engine --serve`` and return its token IDs.

    Reads only the lines belonging to the ``G`` reply: zero or more
    ``@@TOK <id>`` lines, optionally terminated by one ``@@EOS <id>`` line,
    followed by ``@@DONE <gen_n> <ms> ...``. ``@@EOS`` IDs are stop tokens and
    are never part of ``gen_ids`` (matching ``b70_engine.cpp`` and its ``gen_n``
    counter). Returns ``assemble_generated_tokens`` applied to the collected
    ``@@TOK`` IDs.

    Raises ``ValueError`` on ``@@ERR``, missing ``@@DONE``, a ``@@DONE`` token
    count that disagrees with the number of ``@@TOK`` lines, ``@@TOK`` after
    ``@@EOS``, or any unrecognized non-empty line, so a truncated/failed stream
    is never silently scored as model output.
    """
    tok_ids: list[int] = []
    saw_eos = False
    eos_id: int | None = None
    saw_done = False
    done_n: int | None = None
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if saw_done:
            raise ValueError(f"unexpected line after @@DONE: {line!r}")
        parts = line.split()
        tag = parts[0]
        if tag == "@@TOK":
            if saw_eos:
                raise ValueError(f"@@TOK emitted after @@EOS: {line!r}")
            if len(parts) != 2:
                raise ValueError(f"malformed @@TOK line: {line!r}")
            if not parts[1].isascii() or not parts[1].isdigit():
                if parts[1].startswith("-") and parts[1][1:].isascii() and parts[1][1:].isdigit():
                    raise ValueError(f"negative @@TOK id: {line!r}")
                raise ValueError(f"non-integer @@TOK id: {line!r}")
            tok = int(parts[1])
            tok_ids.append(tok)
        elif tag == "@@EOS":
            if saw_eos or len(parts) != 2:
                raise ValueError(f"malformed or duplicate @@EOS line: {line!r}")
            if not parts[1].isascii() or not parts[1].isdigit():
                raise ValueError(f"non-integer or negative @@EOS id: {line!r}")
            eos_id = int(parts[1])
            saw_eos = True
        elif tag == "@@DONE":
            if len(parts) < 3:
                raise ValueError(f"malformed @@DONE line: {line!r}")
            if not parts[1].isascii() or not parts[1].isdigit():
                raise ValueError(f"malformed @@DONE fields: {line!r}")
            done_n = int(parts[1])
            try:
                elapsed_ms = float(parts[2])
            except ValueError:
                raise ValueError(f"malformed @@DONE fields: {line!r}") from None
            if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
                raise ValueError(f"malformed @@DONE elapsed_ms: {line!r}")
            saw_done = True
        elif tag == "@@ERR":
            raise ValueError(f"engine error during G generation: {line}")
        else:
            raise ValueError(f"unexpected protocol line in G transcript: {line!r}")
    if not saw_done:
        raise ValueError("G transcript ended before @@DONE")
    if done_n != len(tok_ids):
        raise ValueError(
            f"@@DONE reports {done_n} tokens but transcript contains {len(tok_ids)} @@TOK lines"
        )
    if saw_eos and not tok_ids and first_tok is not None and eos_id != first_tok:
        raise ValueError(
            f"immediate @@EOS id {eos_id} does not match first_tok {first_tok} in {mode!r} mode: "
            "b70_engine.cpp emits @@EOS <pending_tok> when stopping before the first @@TOK."
        )
    return assemble_generated_tokens(tok_ids, mode=mode, first_tok=first_tok)
