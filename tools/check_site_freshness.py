#!/usr/bin/env python3
"""Check Arcane receipt coverage, generated fragments and site claims.

Run python3 -B tools/check_site_freshness.py in CI. Generated content and
machine-labelled benchmark rows must match. Unmarked prose and Markdown
are advisory unless --strict is set. Historical downloads may legitimately
refer to a release older than the newest development receipt.
"""
from __future__ import annotations

import argparse
import ast
import html
from pathlib import Path
import re
from statistics import mean
import sys

if __package__:
    from . import sync_arcane_site_data as sync
else:
    import sync_arcane_site_data as sync


def visible(text):
    return html.unescape(re.sub(r"<[^>]*>", " ", text)).replace("**", "").strip()


def matches_rate(text, value):
    text = text.replace(",", "").strip()
    if value is None:
        return text in {"—", "–", "-", "Not measured"}
    if not re.fullmatch(r"\d+(?:\.\d+)?", text):
        return False
    precision = len(text.partition(".")[2])
    return float(text) == round(value, precision)


def release_rates(manifest):
    rates = {}
    for profile in manifest["release"]["profiles"]:
        lane, cards = profile["lane"].rsplit("-", 1)
        key = lane.removeprefix("qwen4-")
        key = {"gemma4": "gemma", "iq3s": "iq3", "deepseek41": "deepseek41"}.get(key, key)
        row = rates.setdefault(key + "-" + cards.removesuffix("x"), {})
        row[profile["mode"]] = profile["mean_tps"]
        if profile["mode"] == "lossless":
            row["prefill"] = mean(p["prefill_tps"] for p in profile["prompts"])
    return rates


ROW = re.compile(r"""<tr\b[^>]*\bdata-(release|flashmla)=['"]([^'"]+)['"][^>]*>(.*?)</tr>""", re.S | re.I)
CELL = re.compile(r"<td\b[^>]*>(.*?)</td>", re.S | re.I)


def labelled_rows(text, rates, manifest):
    for match in ROW.finditer(text):
        kind, key, body = match.groups()
        cells = [visible(cell) for cell in CELL.findall(body)]
        if kind == "release":
            if key not in rates or len(cells) != 5:
                yield f"unknown or malformed data-release row {key}"
                continue
            cards = key.rsplit("-", 1)[1]
            fields = ("prefill", "lossless", "balanced", "speed")
            expected = [rates[key].get(field) for field in fields]
            actual = cells[1:]
        else:
            cards, _, mode = key.partition("-")
            profiles = [r for r in manifest["lab"] if r["cards"] == cards + "x" and r["mode"] == mode
                        and "decode_lookup5_tok_s" in r["metrics"] and "GLM-4.7" in (r["model"] or "")]
            if not profiles or len(cells) < 3:
                yield f"unknown or malformed data-flashmla row {key}"
                continue
            fields = ("p256_xmx_tok_s", "p1024_xmx_tok_s", "decode_lookup5_tok_s")
            expected = [profiles[-1]["metrics"][field] for field in fields]
            actual = cells[1].removesuffix(" tok/s").split("/") + [cells[2].removesuffix(" tok/s")]
        if not re.match(rf"^{cards}\s*[×x]", cells[0]) or len(actual) != len(fields):
            yield f"data-{kind} {key}: wrong card count or number of metrics"
            continue
        for field, value, shown in zip(fields, expected, actual):
            if not matches_rate(shown, value):
                yield f"data-{kind} {key} {field}: {shown!r} disagrees with receipt ({value})"


def release_key(line):
    line = line.lower()
    for token, key in (("xebit4", "xebit4"), ("ud-q4_k_xl", "ud4"), ("iq3_s", "iq3"),
                       ("inkling-2", "inkling"), ("qwen3.8-27b", "qwen38"), ("gemma", "gemma"),
                       ("bonsai", "bonsai"), ("deepseek-v4.1", "deepseek41"), ("deepseek41", "deepseek41")):
        if token in line:
            return key
    return None


def markdown_table(text, rates):
    cards = []
    for line in text.splitlines():
        if not line.startswith("|"):
            cards = []
            continue
        cells = [visible(cell) for cell in line.strip("| ").split("|")]
        if "Draft method" in cells:
            cards = re.findall(r"(\d+)\s*[×x]\s*B70", line)
        elif cards and (model := release_key(line)):
            for count, shown in zip(cards, cells[3:]):
                value = rates.get(f"{model}-{count}", {}).get("lossless")
                if not matches_rate(shown, value):
                    yield f"{model} {count}x Lossless decode {shown!r} disagrees with receipt ({value})"


CARD = re.compile(r"\b(\d+)\s*[×x](?:\s*B70)?(?!\w)", re.I)
RATE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*(?:tok|tokens?)/s\b", re.I)
VERSION = re.compile(r"\barcane[ -]+(v\d+\.\d+(?:\.\d+)?[a-z]*)\b", re.I)
WAVE = re.compile(r"\bwave[ -]?(\d+[a-z]+)\b", re.I)
LATEST = re.compile(r"\b(?:latest|current|newest)\b", re.I)
HISTORY = re.compile(r"\b(?:earlier|previous|historical|archive[ds]?|legacy|before)\b", re.I)


RUNTIME_CATALOG = Path("cli/b70_cli/catalog.py")
BUNDLE = re.compile(r"(?<![\w.])(?:bundle|download|shipped|tarball)\b|\bb70\s+pull\b.*--engine-only", re.I)
BENCHMARK = re.compile(r"\b(?:benchmarks?|single-user|sweep)\b", re.I)
UNIVERSAL = re.compile(r"\buniversal\b", re.I)
RELEASE = re.compile(r"\brelease\b", re.I)


def managed_bundle_version(root):
    # Read the one literal the installer uses without importing the CLI or
    # evaluating the expression-valued URLs beside it.
    path = root / RUNTIME_CATALOG
    try:
        catalog = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"{RUNTIME_CATALOG}: invalid catalog syntax") from exc
    entries = [node.value for node in catalog.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "B70_RUNTIME_RELEASE"
                       for target in node.targets)]
    if len(entries) == 1 and isinstance(entries[0], ast.Dict):
        entry = entries[0]
        versions = [value for key, value in zip(entry.keys, entry.values)
                    if isinstance(key, ast.Constant) and key.value == "version"]
        if len(versions) == 1 and isinstance(versions[0], ast.Constant):
            version = versions[0].value
            if isinstance(version, str) and (match := re.fullmatch(r"(v\d+\.\d+(?:\.\d+)?[a-z]*)(?:-universal)?", version, re.I)):
                return match[1].lower()
    raise ValueError(f"{RUNTIME_CATALOG}: expected one literal B70_RUNTIME_RELEASE version")


def headline_blocks(text, rates):
    # The index and downloads hero have multi-line, script-free summaries.
    for block in re.findall(r'<tr\b[^>]*>.*?</tr>|<div class="dl-stat[^"]*">.*?</div>', text, re.S):
        if "#release-results" not in block:
            continue
        line = visible(block)
        model, card = release_key(line), CARD.search(line)
        if not model or not card:
            continue
        key = f"{model}-{card[1]}"
        cells = CELL.findall(block)
        if len(cells) == 2:
            for field, cell in zip(("prefill", "lossless"), cells):
                shown = visible(cell).split()[0]
                expected = rates.get(key, {}).get(field)
                if not matches_rate(shown, expected):
                    yield f"{key} {field} headline {shown} disagrees with receipt ({expected})"
        elif match := RATE.search(line):
            expected = rates.get(key, {}).get("lossless")
            if not matches_rate(match[1], expected):
                yield f"{key} decode headline {match[1]} disagrees with receipt ({expected})"


def prose(text, rates, manifest, bundle):
    release = manifest["release"]["version"]
    latest = manifest["version"]
    # Ignore URLs, old release links, arbitrary scripts and receipt filenames.
    text = re.sub(r"<(script|style)\b.*?</\1>", "", text, flags=re.I | re.S)
    for number, raw in enumerate(text.splitlines(), 1):
        line = visible(re.sub(r"https?://\S+|\]\([^)]+\)", " ", raw))
        if HISTORY.search(line):
            continue
        if "download" in line.lower() and (old := re.search(r"b70-runtime-v[\w.]+-universal", line)):
            yield f"line {number}: download refers to {old[0]}, current managed bundle is Arcane {bundle}"
        current = LATEST.search(line)
        if BUNDLE.search(line):
            valid = {bundle}
        elif UNIVERSAL.search(line):
            # A universal-labelled benchmark can describe an older sweep.
            valid = {release, bundle} if BENCHMARK.search(line) else {bundle}
        elif RELEASE.search(line):
            valid = {release}
        else:
            valid = {latest} if current else {latest, release, bundle}
        for match in VERSION.finditer(line):
            version = match[1].lower()
            if version not in valid:
                yield f"line {number}: check Arcane {version}, expected {' or '.join(sorted(valid))}"
        if current and (tag := WAVE.search(line)):
            wave = "Wave-" + tag[1].upper()
            if wave != manifest["wave"]:
                yield f"line {number}: stale {wave}, latest receipt is {manifest['wave']}"
        # Only compare explicit release headlines. Other tests deliberately
        # report different rates, even for the same model and topology.
        if "lab" in line.lower() or not (model := release_key(line)):
            continue
        card = CARD.search(line)
        speed = RATE.search(line)
        if (card and speed and (release in line or "headline" in line.lower())
                and not re.search("prefill|balanced|speed|context", line, re.I)):
            value = rates.get(f"{model}-{card[1]}", {}).get("lossless")
            if value is not None and not matches_rate(speed[1], value):
                yield f"line {number}: check {model} {card[1]}x decode {speed[1]} against {value}"


def check(root):
    manifest = sync.build_manifest(root)
    changes = sync.plan(root, manifest)
    errors, warnings = [], []
    if sync.MANIFEST in changes:
        errors.append(f"{sync.MANIFEST} missing or stale. Expected {manifest['version']} "
                      f"{manifest['wave']} from {manifest['latest_receipt']}")
    rates = release_rates(manifest)
    bundle = managed_bundle_version(root)
    for name in sync.PAGES:
        path = root / name
        if not path.exists():
            continue
        if name in changes:
            errors.append(f"{name}: stale ARCANE_LIVE_DATA or embedded benchmark JSON")
        text = path.read_text(encoding="utf-8")
        errors.extend(f"{name}: {issue}" for issue in labelled_rows(text, rates, manifest))
        warnings.extend(f"{name}: {issue}" for issue in headline_blocks(text, rates))
        warnings.extend(f"{name}: {issue}" for issue in markdown_table(text, rates))
        warnings.extend(f"{name}: {issue}" for issue in prose(text, rates, manifest, bundle))
    if changes:
        errors.append("Regenerate with python3 -B tools/sync_arcane_site_data.py --write")
    return manifest, errors, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=sync.ROOT)
    parser.add_argument("--strict", action="store_true", help="fail on unmarked prose warnings too")
    args = parser.parse_args()
    try:
        manifest, errors, warnings = check(args.root.resolve())
    except sync.ERRORS as exc:
        print(f"Arcane freshness check failed: {exc}", file=sys.stderr)
        return 1
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors or (args.strict and warnings):
        return 1
    print(f"OK: Arcane {manifest['version']} {manifest['wave']} · {len(warnings)} warnings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
