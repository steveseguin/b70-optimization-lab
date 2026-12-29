# SPDX-License-Identifier: Apache-2.0
"""Offline binary, build-log and disassembly checks."""
import difflib
import json
import re
from typing import List

from ...common import read_json, gate, number
from . import zeinfo
from .diagnostics import parse_ocloc_log, check_log


def normalize_isa(text: str) -> List[str]:
    out: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # Strip volatile hex offsets / labels / timestamps emitted by iga64 / ocloc.
        line = re.sub(r"/\*\s*\[[0-9a-fA-F]+\]\s*\*/\s*", "", line)
        line = re.sub(r"^(?:0x)?[0-9a-fA-F]{4,16}:\s+", "", line)
        line = re.sub(r"//\s*(?:file|path|timestamp|compiled)\b.*$", "", line, flags=re.IGNORECASE)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            out.append(line)
    return out


def _load_zeinfo(path):
    report = read_json(path) if path.suffix == ".json" else zeinfo.scan(path)
    return zeinfo.validate_report(report)


@gate
def cmd_spill_check(args):
    if not args.image and not args.ocloc_log:
        raise ValueError("provide an image or a compiler log")
    if not args.baseline and not args.require_zero_all:
        raise ValueError("specify --baseline or --require-zero-all")
    if args.baseline and not args.image:
        raise ValueError("a baseline requires a candidate image")
    failures, hits = [], []
    result = dict(failures=failures, ocloc_spill_matches=hits)
    if args.image:
        report = result["zeinfo"] = _load_zeinfo(args.image)
        if args.baseline:
            ref = _load_zeinfo(args.baseline)
            changes = zeinfo.added_spills(report, ref)
            result.update(baseline_sha256=ref["sha256"], new_or_changed=changes)
            if changes:
                failures.append(f"new or changed allocations: {len(changes)}")
        if args.require_zero_all:
            for field in ("spills", "private_kernels", "thread_buffer_kernels"):
                if report[field]:
                    failures.append(f"{field}={report[field]}")
            if any(e["scratch_bytes"] for e in report.get("resource_kernels", [])):
                failures.append("nonzero scratch_bytes")
    for path in args.ocloc_log:
        text = path.read_text(encoding="utf-8")
        hits.extend(parse_ocloc_log(text, str(path)))
        error = check_log(text, args.ocloc_exit)
        if error:
            failures.append(f"{path}: {error}")
    result["ocloc_nonzero_spills"] = [h for h in hits if h["bytes"]]
    if result["ocloc_nonzero_spills"]:
        failures.append("compiler reported nonzero spills")
    result["ok"] = not failures
    return int(bool(failures)), result


def _geometry(row):
    if not isinstance(row, dict):
        raise ValueError("invalid kernel summary")
    dims = row.get("required_work_group_size")
    if not isinstance(dims, list) or len(dims) != 3:
        raise ValueError("missing or invalid required_work_group_size")
    for d in dims:
        number(d, "work group dimension", integer=True, positive=True)
    for key in ("grf_count", "simd_size", "slm_size"):
        number(row.get(key), key, integer=True, positive=key != "slm_size")


def _zeinfo_resource_summary(report):
    if not isinstance(report, dict):
        raise ValueError("invalid resource summary")
    if not isinstance(report.get("summary", {}), dict):
        raise ValueError("invalid launch summary")
    summary = {**report, **report.get("summary", {})}
    number(summary.get("launch_count"), "launch_count", integer=True, positive=True)
    for key in ("barriers", "events"):
        value = summary.get(key, summary.get(key[:-1] + "_count"))
        if not isinstance(value, list):
            number(value, key, integer=True)
    if "variants" in report:
        rows = report["variants"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("empty inventory")
        identities = set()
        for row in rows:
            _geometry(row)
            name = row.get("name")
            idx = number(row.get("image_index", 0), "image_index", integer=True)
            if not isinstance(name, str) or not name or (idx, name) in identities:
                raise ValueError("missing or duplicate kernel identity")
            identities.add((idx, name))
            metrics = row.get("metrics", {})
            if not isinstance(metrics, dict):
                raise ValueError("invalid metrics")
            for key in ("spill_bytes", "private_bytes", "scratch_bytes", "spill_fill_bytes"):
                value = row.get(key)
                if value is None and metrics.get(key) == zeinfo._metric(None, omitted=True):
                    value = 0
                if key in metrics and (not isinstance(metrics[key], dict)
                                       or metrics[key].get("status") != "pass"
                                       or metrics[key].get("value") != value):
                    raise ValueError(f"unsupported or inconsistent {key}")
                number(value, key, integer=True)
            if type(row.get("thread_buffer")) is not bool:
                raise ValueError("invalid thread_buffer")
    else:
        _geometry(summary)
        for key in ("kernels", "spills", "private_kernels", "thread_buffer_kernels"):
            number(summary.get(key), key, integer=True, positive=key == "kernels")
        if "sha256" in report:
            zeinfo.validate_report(report)
    # Compare every supplied field including optional ND-range and event ordering.
    result = {k: v for k, v in report.items() if k not in ("sha256", "section_sha256")}
    if isinstance(report.get("images"), list):
        # Section digests include unrelated compiler strings. Compare the parsed data.
        if not all(isinstance(img, dict) for img in report["images"]):
            raise ValueError("invalid image metadata")
        result["images"] = [{k: v for k, v in img.items() if k != "section_sha256"}
                            for img in report["images"]]
    return result


def _resources(path, summary):
    if not path:
        return _zeinfo_resource_summary(read_json(summary))
    report = read_json(path) if path.suffix == ".json" else zeinfo.scan_inventory(path)
    if summary:
        if not isinstance(report, dict) or "summary" in report:
            raise ValueError("invalid report or multiple launch summaries")
        report["summary"] = read_json(summary)
    return _zeinfo_resource_summary(report)


@gate
def cmd_isa_diff(args):
    a, b = (normalize_isa(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate))
    if not a or not b:
        raise ValueError("empty normalized disassembly")
    diff = list(difflib.unified_diff(a, b, fromfile=str(args.baseline),
                                     tofile=str(args.candidate), lineterm=""))
    same = detail = None
    if args.zeinfo_baseline or args.zeinfo_candidate or args.summary_baseline or args.summary_candidate:
        if bool(args.zeinfo_baseline) != bool(args.zeinfo_candidate):
            raise ValueError("provide both resource reports")
        if bool(args.summary_baseline) != bool(args.summary_candidate):
            raise ValueError("provide both launch summaries")
        left = _resources(args.zeinfo_baseline, args.summary_baseline)
        right = _resources(args.zeinfo_candidate, args.summary_candidate)
        same = json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)
        detail = dict(baseline=left, candidate=right)
    ok = not diff and same is not False
    return int(not ok), dict(ok=ok, identical=not diff, baseline_lines=len(a), candidate_lines=len(b),
                             diff_lines=len(diff), diff_preview=diff[:80], resources_match=same,
                             resources=detail)
