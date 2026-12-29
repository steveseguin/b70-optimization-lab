# SPDX-License-Identifier: Apache-2.0
"""Manifest target validation and build receipts."""
import argparse
import hashlib
import json
from pathlib import Path

from ...common import read_json, number
from .zeinfo import scan, added_spills, _scan_inventory_blob
from .diagnostics import _OCLLOC_BAD_RE, _FAILURE


def _manifest_entries(data):
    """Normalize supported manifest shapes into (targets, reject_unlisted)."""
    reject_unlisted = True
    raw = data
    if isinstance(data, dict):
        for flag in ("allow_unlisted", "reject_unlisted", "reject_unknown", "require_explicit_zero_counters"):
            if flag in data and type(data[flag]) is not bool:
                raise ValueError(f"expected boolean {flag}")
        reject_unlisted = bool(
            data.get("allow_unlisted") is not True
            or data.get("reject_unlisted") is True
            or data.get("reject_unknown") is True
        )
        for key in ("targets", "variants", "kernels", "expected"):
            if key in data:
                raw = data[key]
                break
        else:
            reserved = {"version", "schema_version", "sha256", "image", "allow_unlisted",
                        "reject_unlisted", "reject_unknown", "include_unlisted",
                        "require_explicit_zero_counters"}
            mapping = {k: v for k, v in data.items() if k not in reserved}
            raw = mapping

    entries = []
    if isinstance(raw, dict):
        for name, spec in raw.items():
            if isinstance(spec, int) and not isinstance(spec, bool):
                entries.append({"name": name, "count": spec})
            elif isinstance(spec, dict):
                e = dict(spec)
                e.setdefault("name", name)
                entries.append(e)
            elif isinstance(spec, list):
                for sub in spec:
                    if isinstance(sub, dict):
                        e = dict(sub)
                        e.setdefault("name", name)
                        entries.append(e)
                    elif isinstance(sub, int) and not isinstance(sub, bool):
                        entries.append({"name": name, "image_index": sub, "count": 1})
                    else:
                        raise ValueError(f"Invalid manifest entry for {name}: {sub!r}")
            else:
                raise ValueError(f"Invalid manifest spec for {name}")
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                entries.append({"name": item})
            elif isinstance(item, dict):
                entries.append(dict(item))
            else:
                raise ValueError(f"Invalid manifest entry: {item!r}")
    else:
        raise ValueError("Manifest must be a JSON object or list")

    targets = []
    for e in entries:
        name = e.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Manifest target missing name: {e!r}")
        for key in ("spill_bytes", "spill_fill_bytes", "private_bytes", "scratch_bytes",
                    "grf_count", "simd_size", "slm_size"):
            if key in e:
                number(e[key], key, integer=True)
        image_index = e.get("image_index")
        if image_index is not None:
            if type(image_index) is not int or image_index < 0:
                raise ValueError(f"Invalid image_index for {name}")
        counts = [e[k] for k in ("count", "multiplicity", "expected_count") if k in e]
        if len(counts) > 1:
            raise ValueError(f"multiple counts for {name}")
        count = counts[0] if counts else 1
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"Invalid expected count for {name}: {count!r}")
        if any(t["name"] == name and (t["image_index"] is None or image_index is None
                                      or t["image_index"] == image_index) for t in targets):
            raise ValueError(f"duplicate or overlapping manifest target {name}")
        targets.append({"name": name, "image_index": image_index, "count": count})
    if not targets:
        raise ValueError("Manifest declares no target variants")
    return targets, reject_unlisted


def strict_g2_receipt(image_path, manifest_path, ocloc_log_path, ocloc_exit):
    """Audit declared target variants in .ze_info inventory v2 together with ocloc stderr/exit."""
    failures = []
    receipt = {
        "version": 2,
        "sha256": None,
        "ocloc_log_sha256": None,
        "ocloc_exit": ocloc_exit,
        "status": "unverified",
        "failures": failures,
    }

    # Missing/unreadable ocloc log can never produce a verified pass.
    log_bytes = None
    if ocloc_log_path is not None:
        try:
            p = Path(ocloc_log_path)
            if p.is_file():
                log_bytes = p.read_bytes()
        except OSError:
            log_bytes = None
    if log_bytes is None:
        failures.append("ocloc log is missing or unreadable")
        return receipt
    receipt["ocloc_log_sha256"] = hashlib.sha256(log_bytes).hexdigest()

    image_blob = None
    if image_path is not None:
        try:
            image_blob = Path(image_path).read_bytes()
            receipt["sha256"] = hashlib.sha256(image_blob).hexdigest()
        except OSError:
            pass
    if receipt["sha256"] is None or image_blob is None:
        failures.append("image binary is missing or unreadable")
        return receipt

    if manifest_path is None:
        failures.append("manifest is required for --strict-g2")
        return receipt
    try:
        manifest_data = read_json(manifest_path)
    except (OSError, ValueError, RecursionError) as exc:
        failures.append(f"manifest unreadable or invalid JSON: {exc}")
        return receipt

    if isinstance(manifest_data, dict):
        pinned_sha = manifest_data.get("sha256")
        if pinned_sha is not None and (not isinstance(pinned_sha, str) or pinned_sha.lower() != receipt["sha256"].lower()):
            failures.append(f"manifest sha256 mismatch: expected {pinned_sha!r}, got {receipt['sha256']}")

    hard_unverified = False
    if ocloc_exit is None:
        failures.append("ocloc exit code was not provided")
        hard_unverified = True
    elif type(ocloc_exit) is not int or ocloc_exit != 0:
        failures.append(f"ocloc exited with nonzero code {ocloc_exit}")

    log_text = log_bytes.decode("utf-8", errors="replace")
    bad_lines = [line.strip() for line in log_text.splitlines()
                 if _OCLLOC_BAD_RE.search(line) or _FAILURE.search(line)]
    if bad_lines:
        preview = "; ".join(bad_lines[:5])
        failures.append(f"ocloc stderr/log has spill or error diagnostics ({len(bad_lines)}): {preview}")

    try:
        inv = _scan_inventory_blob(image_blob, str(image_path))
    except ValueError as exc:
        failures.append(f"ze_info inventory failed: {exc}")
        receipt["status"] = "fail"
        return receipt

    try:
        targets, reject_unlisted = _manifest_entries(manifest_data)
    except (ValueError, OverflowError) as exc:
        failures.append(f"invalid manifest targets: {exc}")
        receipt["status"] = "fail"
        return receipt

    require_explicit = bool(isinstance(manifest_data, dict) and manifest_data.get("require_explicit_zero_counters") is True)
    # Real IGC/NEO 26.44 .ze_info v1.74 omits zero-valued spill/private/scratch keys; simd_size and
    # spill_fill_bytes (fail-closed on malformed per_thread_memory_buffers) are always required.
    required_fields = (
        ("spill_bytes", "spill_fill_bytes", "private_bytes", "scratch_bytes", "simd_size")
        if require_explicit
        else ("spill_fill_bytes", "simd_size")
    )
    variants = inv["variants"]
    matched_ids = set()
    variant_failures = False
    for t in targets:
        label = (f"{t['name']}@image[{t['image_index']}]"
                 if t["image_index"] is not None else f"{t['name']} (any image)")
        matched = [
            (idx, v) for idx, v in enumerate(variants)
            if v["name"] == t["name"]
            and (t["image_index"] is None or v["image_index"] == t["image_index"])
        ]
        if len(matched) != t["count"]:
            variant_failures = True
            if not matched:
                failures.append(f"manifest target variant absent: {label}")
            else:
                failures.append(
                    f"manifest target {label} matched {len(matched)} variants, expected {t['count']} "
                    "(ambiguous duplicate or unexpected variant)"
                )
        for idx, v in matched:
            matched_ids.add(idx)
            vlabel = f"{v['name']} (image_index={v['image_index']})"
            for field in required_fields:
                if v.get(field) is None:
                    variant_failures = True
                    failures.append(f"{vlabel}: missing required metadata counter {field}")
            if v.get("simd_size") is not None and v["simd_size"] <= 0:
                variant_failures = True
                failures.append(f"{vlabel}: simd_size={v['simd_size']} <= 0")
            for field in ("spill_bytes", "spill_fill_bytes", "private_bytes"):
                val = v.get(field)
                if val is not None and val != 0:
                    variant_failures = True
                    failures.append(f"{vlabel}: {field}={val} != 0")
            if v.get("thread_buffer") is not False:
                variant_failures = True
                failures.append(f"{vlabel}: thread_buffer={v.get('thread_buffer')} (expected False)")

    if reject_unlisted:
        for idx, v in enumerate(variants):
            if idx not in matched_ids:
                variant_failures = True
                failures.append(f"unexpected unlisted variant {v['name']} (image_index={v['image_index']})")

    receipt["variants"] = [variants[i] for i in sorted(matched_ids)]
    if failures:
        confirmed_fail = bool(bad_lines or variant_failures or (ocloc_exit is not None and ocloc_exit != 0))
        receipt["status"] = "unverified" if hard_unverified and not confirmed_fail else "fail"
    else:
        receipt["status"] = "pass"
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--baseline", type=Path, help="Reject new or changed spills vs an AOT image or saved scan JSON")
    parser.add_argument("--strict-g2", action="store_true",
                        help="Strict inventory v2 gate against manifest target variants and ocloc log")
    parser.add_argument("--manifest", type=Path, help="Target variant manifest JSON for --strict-g2")
    parser.add_argument("--ocloc-log", type=Path, help="ocloc stderr/log path for --strict-g2")
    parser.add_argument("--ocloc-exit", type=int, default=None, help="ocloc exit code for --strict-g2")
    args = parser.parse_args(argv)
    if args.strict_g2:
        receipt = strict_g2_receipt(args.image, args.manifest, args.ocloc_log, args.ocloc_exit)
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        return 0 if receipt["status"] == "pass" else 1
    if args.image is None:
        parser.error("the following arguments are required: image")
    result = scan(args.image)
    if args.baseline:
        reference = (read_json(args.baseline) if args.baseline.suffix == ".json" else scan(args.baseline))
        result["new_or_changed"] = added_spills(result, reference)
        result["baseline_sha256"] = reference["sha256"]
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(bool(result["new_or_changed"] if args.baseline else result["spills"]))
