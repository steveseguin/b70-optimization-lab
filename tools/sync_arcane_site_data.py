#!/usr/bin/env python3
"""Generate the Arcane benchmark manifest and opt-in site fragments.

Run with --check in CI or --write to refresh. --manifest-only leaves pages alone.
Use <!-- ARCANE_LIVE_DATA:START -->...<!-- ARCANE_LIVE_DATA:END --> for
the latest versioned lab stamp. After START, optionally put version, wave, date, native, release
(the lossless sweep table), json, or a JSON Pointer such as /release/version.
The site's <!-- ARCANE_LIVE_DATA:headline -->...<!-- /ARCANE_LIVE_DATA:headline -->
uses the latest receipt and only displays a rate with a matching parity check.
A JSON script with id="arcane-live-benchmarks" or a literal JSON assignment to
window.ARCANE_LIVE_BENCHMARKS can also stand alone. No markers are inserted.

All benchmark sources are repository-relative filenames plus JSON Pointers.
The native worker comparison derives its numbers independently of the release
sweep. The generated tables round only for display.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

if __package__:
    from . import arcane_recent_results as recent
    from . import arcane_source_results as native
else:
    import arcane_recent_results as recent
    import arcane_source_results as native

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "data/arcane-live-benchmarks.json"
PAGES = ("index.html", "downloads.html", "own-runtime.html", "minicpm-o.html", "README.md", "llms.txt")
RECEIPT = re.compile(r"arcane-(v(\d+)\.(\d+)(?:\.(\d+))?([a-z]*))(?:-.*)?-receipts\.json$")
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError)


def receipt_order(path):
    match = RECEIPT.fullmatch(path.name)
    if not match:
        raise ValueError(f"unrecognized Arcane receipt name: {path.name}")
    _, major, minor, patch, suffix = match.groups()
    return int(major), int(minor), int(patch or 0), len(suffix), suffix, path.name


def pick(row, *fields):
    return {key: row[key] for key in fields}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def unique_fields(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def read_receipt(path, root):
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_fields)
    if not isinstance(data, dict) or not data:
        raise ValueError("empty or invalid receipt")
    version, major, minor, _patch, suffix = RECEIPT.fullmatch(path.name).groups()
    wave = data.get("wave")
    if suffix:
        tag = f"Wave-{major}{minor}{suffix.upper()}"
        if wave and wave.split()[0] != tag:
            raise ValueError(f"expected {tag}, found {wave}")
        wave = tag
    sweep = data.get("sweep", {})
    for record in (data, sweep):
        for key, value in record.items():
            if key.endswith("total_new_gpu_faults") and value != 0:
                raise ValueError(f"{key}={value}")
        if record.get("aborted") or record.get("status", "ok") not in ("ok", "pass", "passed"):
            raise ValueError("aborted or failed receipt")
    stamp = data.get("timestamp_utc") or sweep.get("created")
    if not stamp:
        raise ValueError("missing receipt timestamp")
    when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if when.tzinfo is None:
        raise ValueError("missing timestamp timezone")
    commit = data.get("git_rev") or data.get("commit") or sweep.get("git_rev")
    return data, {
        "path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
        "version": version, "wave": wave, "timestamp_utc": when.astimezone(timezone.utc).isoformat(),
        "commit": commit,
    }


def inventory(root):
    # Dispatch names are support metadata, never evidence of measured performance.
    source = "arcane/README.md"
    text = (root / source).read_text(encoding="utf-8")
    section = text.split("## Supported models\n", 1)[1].split("\n## ", 1)[0]
    models = {}
    for graph, keys in re.findall(r"^\| \[([^]]+)\]\([^)]+\) · ([^|]+)\|", section, re.M):
        for key in re.findall(r"`([a-z0-9_]+(?:-[a-z0-9_]+)*)`", keys):
            models.setdefault(key, []).append(graph)
    declared = re.search(r"(\d+)\s+GGUF architecture keys", section)
    if not declared or len(models) != int(declared[1]):
        raise ValueError(f"{source}: supported model table disagrees with architecture count")
    return {"source": source + "#supported-models", "gguf": models}


def release_sweep(data, source):
    sweep = data["sweep"]
    if (sweep["gpu_holders_at_start"] or sweep["busy_gpus_allowed"] or sweep["kernel_log_lost"]
            or sweep["total_new_gpu_faults"] != 0 or not data["receipts"]):
        raise ValueError("release sweep lacks clean idle-card and kernel-log coverage")
    profiles = []
    seen = set()
    for index, row in enumerate(data["receipts"]):
        path = f"{source['path']}#/receipts/{index}"
        expected = row["expected"]
        lane, mode = row["lane"], row["mode"]
        tp = expected["tp"]
        if (row["status"] != "ok" or expected["mode"] != mode or (lane, mode) in seen
                or mode not in ("lossless", "balanced", "speed")
                or (mode == "lossless" and expected["kv"] not in ("f16", "bf16"))
                or len(set(row["cards"].split(","))) != tp or not lane.endswith(f"-{tp}x")):
            raise ValueError(f"{path}: invalid release profile")
        seen.add((lane, mode))
        prompts = []
        for p in row["prompts"]:
            fields = ("prefill_tokens", "prefill_tps", "decode_tokens", "decode_tps")
            if (p["status"] != "ok" or p["rc"] or p["new_gpu_faults"] or p["kernel_log_lost"]
                    or p["metadata_problems"] or not all(positive(p[k]) for k in fields)):
                raise ValueError(f"{path}: failed prompt or invalid timing")
            prompts.append(pick(p, "class", *fields))
        if (sorted(p["class"] for p in prompts) != sorted(sweep["prompts"]) or not prompts
                or not math.isclose(mean(p["decode_tps"] for p in prompts), row["mean_tps"])):
            raise ValueError(f"{path}: prompt set or mean_tps mismatch")
        profiles.append({
            "source": path, **pick(row, "run_id", "lane", "label", "mode", "expected", "mean_tps"),
            "model": Path(row["model"]).name, "prompts": prompts,
        })
    return {
        "version": source["version"], "source": source["path"] + "#/sweep",
        "hardware": data["title"], "method": data["footnote"],
        **pick(sweep, "git_rev", "bin_sha256", "prompts_sha256", "ctx", "gen", "temp"),
        "skipped": [pick(r, "lane", "reason") for r in sweep["skipped_lanes"]],
        "profiles": profiles,
    }


# Lab receipts use different field names for each A/B test. Keep the names,
# controls and exactness flags together, without choosing the largest number.
FAMILIES = (
    ("bonsai", "Bonsai"), ("qwen38", "Qwen3.8"), ("qwen4", "Qwen4"),
    ("inkling", "Inkling-2"), ("lfm3", "LFM3"), ("lfm2", "LFM2"),
    ("gemma4", "Gemma-4"), ("ornith", "Ornith"), ("qwen35", "Qwen3.5 family"),
    ("ink_wide", "Inkling-2"),
    ("mla_moe", "MLA MoE"),
    ("deepseek41", "DeepSeek-V4.1-Flash"),
)


def lab_profiles(row, pointer, checks=None, model=None, declared_cards=frozenset()):
    if row.get("verified") is False or row.get("status", "ok") not in ("ok", "pass", "passed"):
        raise ValueError(f"{pointer}: unverified or failed measurement")
    checks = {**(checks or {}), **{k: v for k, v in row.items()
                                  if type(v) is bool or k.endswith("_parity_tokens")}}
    model = row.get("model", model)
    # A canonical card count explicitly scopes this subtree. A track name can
    # describe multiple setups, and a device selector alone is not a count.
    card_label = row.get("cards")
    if isinstance(card_label, str):
        if re.fullmatch(r"[1-9][0-9]*x", card_label):
            declared_cards = declared_cards | {card_label}
        elif declared_cards and re.fullmatch(r"[0-9]+(?:,[0-9]+)*", card_label):
            devices = {int(device) for device in card_label.split(",")}
            declared_cards = declared_cards | {f"{len(devices)}x"}
    name = pointer.split("#")[1].lower()
    metrics = {k: v for k, v in row.items()
               if k.endswith(("_tok_s", "_tps", "_ms")) or k == "tok_s"}
    if metrics:
        for key, value in metrics.items():
            values = value.values() if isinstance(value, dict) else (value,)
            if not all(positive(n) for n in values):
                raise ValueError(f"{pointer}: invalid {key}")
        label = row.get("label", "")
        # Do not infer topology from track titles. Any contradictory evidence
        # from declarations, subtest paths or metric names leaves it unknown.
        scope = name.split("/")[2:]
        topology = re.findall(r"(?:^|[-_ /])(\d+x|tp\d+)(?=$|[-_ /])",
                              " ".join(scope + list(metrics)))
        cards = declared_cards | {t[2:] + "x" if t.startswith("tp") else t for t in topology}
        mode = row.get("mode") or next((m for m in ("lossless", "balanced", "speed")
                                       if m in name or m in label.lower()
                                       or all(k.startswith(m + "_") for k in metrics)), None)
        # A row can report a reference measurement in another quality mode,
        # even when its own mode or track name declares a single mode.
        # Keep the named metrics but do not expose mixed rows as single-mode.
        named_modes = {m for m in ("lossless", "balanced", "speed")
                       if any(re.search(rf"(?:^|_){m}(?:_|$)", k) for k in metrics)}
        if mode in ("lossless", "balanced", "speed") and named_modes - {mode}:
            mode = None
        if mode == "balanced":
            checks = {k: v for k, v in checks.items() if not k.startswith("lossless")}
        shape = {k: row[k] for k in ("input_tokens", "prefill_tokens", "max_tokens") if k in row}
        yield {
            "source": pointer,
            "model": model or next((title for token, title in FAMILIES if token in name), None),
            "cards": next(iter(cards)) if len(cards) == 1 else None,
            "mode": mode, **({"label": label} if label else {}),
            **shape, "metrics": metrics, "checks": checks,
        }
    for key, child in row.items():
        if isinstance(child, dict) and key not in ("prompts", "tok_s"):
            yield from lab_profiles(child, f"{pointer}/{key}", checks, model, declared_cards)


def add_media(media, vision, data, path):
    # Later vision runs supersede the same case. Some suites and footnotes
    # were carried forward unchanged from earlier waves.
    for i, row in enumerate(data.get("runs", [])):
        if row.get("variant") != "xmx":
            continue
        key = row["model_label"], row["resolution_id"]
        quality = ("exact_match", "ocr_recall", "table_qa_accuracy", "ui_hit", "xmx_token_parity")
        vision[key] = {
            "source": f"{path}#/runs/{i}",
            **pick(row, "model_label", "arch", "resolution_id", "width", "height",
                   "encode_cold_ms", "prefill_ttft_ms", "decode_tok_s"),
            **{k: row[k] for k in quality if k in row},
        }
    for key in ("video_runs", "qwen35_8frame_video_runs"):
        for i, row in enumerate(data.get(key, [])):
            media["video"].append({
                "source": f"{path}#/{key}/{i}",
                **pick(row, "model_label", "case", "n_frames", "encode_cold_ms", "frames_per_s",
                       "prefill_ttft_ms", "decode_tok_s", "temporal_recall", "temporal_order_ok"),
            })
    for key, records in data.items():
        if key.startswith("video_8f_1080p_wave"):
            media["video"].append({"source": f"{path}#/{key}", "models": records})
    if "track_b_vit_fast_fp16" in data:
        key = "track_b_vit_fast_fp16"
        media["mode_comparison"].append({"source": f"{path}#/{key}", **data[key]})
    if "live_xpu_asr_to_qwen4" in data:
        key = "live_xpu_asr_to_qwen4"
        media["audio"].append({
            "source": f"{path}#/{key}",
            **pick(data[key], "asr_model", "asr_device", "llm_model", "clip_seconds", "cold_e2e_ms"),
        })


def coverage(release, lab):
    # Only actual prompt lengths count. A configured ctx or a name containing
    # "128" (e.g. masked wide decoding) cannot establish a filled 128K run.
    six = [r["source"] for r in release["profiles"] if r["expected"]["tp"] == 6]
    six.extend(r["source"] for r in lab if r["cards"] == "6x")
    long = [f"{r['source']}/prompts/{i}" for r in release["profiles"]
            for i, prompt in enumerate(r["prompts"]) if prompt["prefill_tokens"] in (128000, 131072)]
    long.extend(r["source"] for r in lab if r.get("prefill_tokens", r.get("input_tokens")) in (128000, 131072))
    return {key: {"status": "measured" if rows else "pending receipt", "sources": rows}
            for key, rows in (("6x", six), ("128k", long))}


def build_manifest(root):
    paths = sorted((root / "docs/release-notes").glob("arcane-*-receipts.json"), key=receipt_order)
    if not paths:
        raise ValueError("no Arcane receipts in docs/release-notes")
    sources, lab, vision = [], [], {}
    media = {"vision": [], "video": [], "audio": [], "mode_comparison": []}
    release = None
    for path in paths:
        try:
            data, source = read_receipt(path, root)
            sources.append(source)
            if "sweep" in data:
                release = release_sweep(data, source)
            for key, value in data.items():
                if key == "wave16o_track_a_bonsai_mtp" and source["version"] == "v1.6o":
                    # Two distinct models in one object, copied into later vision files.
                    for prefix, model in (("bonsai_", "Bonsai"), ("qwen4_", "Qwen4")):
                        fields = {k: v for k, v in value.items() if k.startswith(prefix)}
                        lab.extend(lab_profiles(fields, f"{source['path']}#/{key}", model=model))
                elif key == "lanes" or key.startswith(("track", "long_context")):
                    if key == "track_b_vit_fast_fp16":
                        continue
                    lab.extend(lab_profiles(value, f"{source['path']}#/{key}"))
            add_media(media, vision, data, source["path"])
        except ERRORS as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    if not release:
        raise ValueError("missing Arcane release sweep")
    latest = sources[-1]
    media["vision"] = list(vision.values())
    return {
        **pick(latest, "version", "wave", "timestamp_utc", "commit"),
        "date": latest["timestamp_utc"][:10], "latest_receipt": latest["path"],
        "latest_recorded_commit": next((pick(s, "path", "commit") for s in reversed(sources)
                                        if s["commit"]), None),
        "sources": sources,
        "architectures": inventory(root),
        **({"native": native.build(root)} if (root / native.FOLDER).is_dir() else {}),
        **({"recent": recent.build(root)} if (root / recent.MUSE).is_file() else {}),
        "release": release,
        "lab_scope": "Separate development tests. Only explicit modes and card counts are shown. "
                     "Cache and wide-batch diagnostics are excluded from release headlines.",
        "lab": lab,
        "multimodal": media,
        "coverage": coverage(release, lab),
    }


def release_table(release, is_html):
    title = (f"Arcane {release['version']} · {release['hardware']} · Lossless · "
             "mean prompt rates in tok/s")
    columns = ["Model", "Cards", "Prefill", "Decode"]
    rows = []
    for profile in release["profiles"]:
        if profile["mode"] == "lossless":
            prefill = mean(p["prefill_tps"] for p in profile["prompts"])
            rows.append([profile["model"], str(profile["expected"]["tp"]),
                         f"{prefill:,.1f}", f"{profile['mean_tps']:,.1f}"])
    if is_html:
        header = "".join(f"<th>{col}</th>" for col in columns)
        body = ["<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in row) + "</tr>" for row in rows]
        return "\n".join([f"<table><caption>{html.escape(title)}</caption>",
                          f"<thead><tr>{header}</tr></thead><tbody>", *body, "</tbody></table>"])
    table = [columns, ["---"] * len(columns), *rows]
    return title + "\n\n" + "\n".join("| " + " | ".join(row) + " |" for row in table)


def inline_json(data):
    # Prevent a receipt string from closing an HTML script element.
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def headline(manifest, is_html):
    """A specific paired prefill/decode check, never a maximum across tests.

    A newer wave without this test gets a link, not the previous wave's rates.
    """
    path = manifest["latest_receipt"]
    stamp = (manifest["wave"] or manifest["version"]).replace("Wave-", "Wave ")
    title = f"Versioned lab test · {stamp}"
    lines = []
    for row in manifest["lab"]:
        if (row["source"].split("#")[0] != path or row["model"] != "Inkling-2"
                or row["mode"] != "lossless" or row["cards"] != "2x"
                or row["checks"].get("exact_0ulp_vs_1x") is not True):
            continue
        metrics = row["metrics"]
        prefill = next((k for k in metrics if re.fullmatch(r"tp2_p\d+_tok_s", k)), None)
        if prefill and "tp2_decode_tok_s" in metrics:
            tokens = prefill.split("_")[1][1:]
            read, write = (f"{metrics[k]:,} tok/s" for k in (prefill, "tp2_decode_tok_s"))
            if is_html:
                read, write = f"<b>{read}</b>", f"<b>{write}</b>"
            lines = [f"In a separate two-card test, Inkling-2-Mini read {tokens} tokens "
                     f"at {read} and wrote at {write}.", "Output matched the single-card run."]
            break
    if is_html:
        return "\n".join(['<p class="lab-check">', f"  <strong>{html.escape(title)}</strong>",
                          *("  " + line for line in lines),
                          f'  <a href="{html.escape(path)}">Lab measurements (JSON)</a>', "</p>"])
    return " ".join([title, *lines, f"[Lab measurements (JSON)]({path})"])


def fragment(selector, manifest, is_html):
    if selector == "muse_context":
        return recent.muse_table(manifest["recent"]["muse"])
    if selector == "deepseek_latency":
        return recent.deepseek_table(manifest["recent"]["deepseek"])
    if selector == "recent_summary":
        return recent.summary(manifest["recent"])
    if selector == "headline":
        return headline(manifest, is_html)
    if selector in ("", "summary"):
        return (f"Arcane {manifest['version']} · {manifest['wave'] or 'release'} · "
                f"{manifest['date']} UTC")
    if selector == "native":
        return native.table(manifest["native"], is_html)
    if selector == "release":
        return release_table(manifest["release"], is_html)
    if selector == "json":
        return inline_json(manifest)
    if selector in ("version", "wave", "date"):
        selector = "/" + selector
    if not selector.startswith("/"):
        raise ValueError(f"unknown ARCANE_LIVE_DATA selector {selector!r}")
    value = manifest
    for key in selector[1:].split("/"):
        key = key.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    if isinstance(value, str):
        return html.escape(value) if is_html else value
    return inline_json(value)


MARKER = re.compile(r"<!--\s*(/?)ARCANE_LIVE_DATA:(START|END|headline)\b(.*?)-->", re.S)
SCRIPT = re.compile(r"<script\b([^>]*)>", re.I)
JSON_ID = re.compile(r"""\sid\s*=\s*(['"])arcane-live-benchmarks\1""", re.I)
JSON_TYPE = re.compile(r"""\stype\s*=\s*(['"])application/json\1""", re.I)
ASSIGN = re.compile(r"(?:^|(?<=[;>]))[ \t]*window\.ARCANE_LIVE_BENCHMARKS\s*=(?!=)\s*", re.M)


def embedded(text, payload):
    """Replace only JSON values, leaving script attributes and adjacent JS alone."""
    edits = []
    for start in SCRIPT.finditer(text):
        if not JSON_ID.search(start[1]):
            continue
        end = re.compile(r"</script\s*>", re.I).search(text, start.end())
        if not end or not JSON_TYPE.search(start[1]):
            raise ValueError("expected a closed application/json script for arcane-live-benchmarks")
        edits.append((start.end(), end.start()))
    for match in ASSIGN.finditer(text):
        if any(a <= match.start() < b for a, b in edits):
            continue
        try:
            value, end = json.JSONDecoder().raw_decode(text, match.end())
        except ValueError as exc:
            raise ValueError("expected a JSON object after window.ARCANE_LIVE_BENCHMARKS =") from exc
        if not (isinstance(value, dict) or value is None) or not re.match(
                r"[ \t]*(?:;|\r?\n|</script\s*>|$)", text[end:], re.I):
            raise ValueError("expected a standalone window.ARCANE_LIVE_BENCHMARKS assignment")
        edits.append((match.end(), end))
    for begin, end in sorted(edits, reverse=True):
        text = text[:begin] + payload + text[end:]
    return text


def render_page(text, name, manifest):
    if "ARCANE_LIVE_" not in text and "arcane-live-benchmarks" not in text.lower():
        return text
    edits = []
    start = None
    for match in MARKER.finditer(text):
        tag = match[1] + match[2]
        if tag in ("START", "headline"):
            if start:
                raise ValueError("nested ARCANE_LIVE_DATA markers")
            start = match
            continue
        if (not start or match[3].strip()
                or tag != ("END" if start[2] == "START" else "/headline")):
            raise ValueError("unmatched ARCANE_LIVE_DATA:END")
        selector = start[3].strip() if start[2] == "START" else "headline"
        body = text[start.end():match.start()]
        # A pair may delimit the script itself. Preserve its wrapper.
        wrapper = any(JSON_ID.search(s[1]) for s in SCRIPT.finditer(body)) or ASSIGN.search(body)
        if not wrapper or selector not in ("", "json"):
            content = fragment(selector, manifest, name.endswith(".html"))
            if "\n" in body or "\n" in content:
                newline = "\r\n" if "\r\n" in text else "\n"
                prefix = text[text.rfind("\n", 0, start.start()) + 1:start.start()]
                indent = prefix if prefix.isspace() else ""
                sep = newline + indent
                content = sep + content.replace("\n", sep) + sep
            edits.append((start.end(), match.start(), content))
        start = None
    if start or text.count("ARCANE_LIVE_DATA:") != len(MARKER.findall(text)):
        raise ValueError("unclosed or malformed ARCANE_LIVE_DATA markers")
    for begin, end, content in reversed(edits):
        text = text[:begin] + content + text[end:]
    return embedded(text, inline_json(manifest))


def plan(root, manifest, manifest_only=False):
    """Validate every block before writing anything. Compare exact UTF-8 bytes."""
    changes = {}
    expected = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    for name in (MANIFEST,) if manifest_only else (MANIFEST, *PAGES):
        path = root / name
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError(f"{name}: symlink refused")
        if name != MANIFEST and not path.exists():
            continue
        before = path.read_bytes() if path.exists() else None
        try:
            after = expected if name == MANIFEST else render_page(before.decode("utf-8"), name, manifest)
        except ERRORS as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if before != after.encode("utf-8"):
            changes[name] = after.encode("utf-8")
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="report stale files without writing")
    action.add_argument("--write", action="store_true", help="refresh the manifest and marked content")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest-only", action="store_true", help="skip page fragments")
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        manifest = build_manifest(root)
        changes = plan(root, manifest, args.manifest_only)
        if args.check and changes:
            print("Stale Arcane data: " + ", ".join(changes) + ". Run sync_arcane_site_data.py --write.",
                  file=sys.stderr)
            return 1
        for name, content in changes.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            print(f"Updated {name}")
        print(f"OK: {manifest['version']} {manifest['wave']} · {len(manifest['sources'])} receipts")
        return 0
    except ERRORS as exc:
        print(f"Arcane sync failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
