#!/usr/bin/env python3
"""Compare register spill metadata in uncompressed Intel GPU AOT images.

Read the execution environment in each .ze_info kernel entry. Compiler
versions differ in how they spell the byte counters. A private array or
single-space scratch allocation alone does not establish a register spill.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct


def sections(blob):
    """Find the .ze_info sections of embedded 64-bit little-endian zebins."""
    for elf in re.finditer(rb"\x7fELF\x02\x01\x01", blob):
        base = elf.start()
        if len(blob) - base < 64:
            continue
        # e_machine EM_INTELGT
        if struct.unpack_from("<H", blob, base + 18)[0] != 205:
            continue
        offset, = struct.unpack_from("<Q", blob, base + 40)
        stride, count, names = struct.unpack_from("<HHH", blob, base + 58)
        header = base + offset
        if not offset or stride != 64 or header + 64 > len(blob):
            raise ValueError("Missing Intel GPU ELF section table")
        if not count:
            count, = struct.unpack_from("<Q", blob, header + 32)
        if names == 0xffff:
            names, = struct.unpack_from("<I", blob, header + 40)
        if names >= count or header + count * stride > len(blob):
            raise ValueError("Invalid Intel GPU ELF section count")

        def payload(i):
            pos, size = struct.unpack_from("<QQ", blob, header + i * stride + 24)
            if base + pos + size > len(blob):
                raise ValueError("Truncated Intel GPU section")
            return blob[base + pos:base + pos + size]

        strings = payload(names)
        for index in range(count):
            start, = struct.unpack_from("<I", blob, header + index * stride)
            if strings.startswith(b".ze_info\0", start):
                yield payload(index)
                break
        else:
            raise ValueError("Intel GPU image without .ze_info")


def kernels(section):
    # Match only kernels, excluding the separate kernels_misc_info argument list.
    body = re.search(rb"(?ms)^kernels:[ \t]*\n(.*?)(?=^\S|\Z)", section)
    if not body:
        raise ValueError("Missing .ze_info kernels")
    parts = re.split(rb"(?m)^  - name:[ \t]*", body[1])
    if len(parts) < 2:
        raise ValueError("Empty .ze_info kernels")
    for entry in parts[1:]:
        raw, _, info = entry.partition(b"\n")
        name = raw.decode().strip().strip("'")
        env = re.search(rb"(?ms)^    execution_env:[ \t]*\n(.*?)(?=^    \S|\Z)", info)
        if not name or not env or b"simd_size:" not in env[1]:
            raise ValueError(f"Invalid kernel metadata for {name}")

        def size(field):
            values = re.findall(rb"(?m)^ +" + field + rb"(?:_mem(?:ory)?)?_size:[ \t]*(\d+)[ \t]*$", env[1])
            return max(map(int, values), default=0)

        # Older compilers can emit a separate buffer with explicit spill_fill usage.
        buffers = re.split(rb"(?m)^      - type:", info.partition(b"per_thread_memory_buffers:")[2])[1:]
        spill_fill = 0
        for b in buffers:
            if re.search(rb"\busage:\s*spill_fill\b", b):
                amount = re.search(rb"\bsize:\s*(\d+)", b)
                if not amount:
                    raise ValueError(f"Missing spill allocation size for {name}")
                spill_fill += int(amount[1])
        yield dict(name=name, spill_bytes=size(b"spill"), spill_fill_bytes=spill_fill,
                   private_bytes=size(b"private"), scratch_bytes=size(b"scratch"),
                   thread_buffer=bool(buffers))


def scan(path):
    blob = Path(path).read_bytes()
    rows, images = [], 0
    for section in sections(blob):
        images += 1
        rows.extend(kernels(section))
    if not rows:
        raise ValueError(f"No uncompressed Intel AOT kernels in {path}")
    spills = [r for r in rows if r["spill_bytes"] or r["spill_fill_bytes"]]
    return dict(sha256=hashlib.sha256(blob).hexdigest(), images=images, kernels=len(rows),
                spills=len(spills), spill_kernels=spills,
                private_kernels=sum(bool(r["private_bytes"]) for r in rows),
                thread_buffer_kernels=sum(r["thread_buffer"] for r in rows))


def added_spills(report, baseline):
    """Compare per-kernel counters with multiplicity, so equal totals cannot hide a new spill."""
    def counts(r):
        return Counter((e["name"], e["spill_bytes"], e["spill_fill_bytes"]) for e in r["spill_kernels"])
    return sorted((counts(report) - counts(baseline)).elements())


def _clean_scalar(raw):
    text = raw.decode("utf-8", errors="replace").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return text.strip()


def _image_fields(section):
    head = re.split(rb"(?m)^kernels:[ \t]*(?:\r?\n|$)", section, maxsplit=1)[0]
    out = {}
    for field in (b"device", b"architecture"):
        m = re.search(rb"(?m)^[ \t]*" + field + rb":[ \t]*(\S.*?)[ \t]*(?:\r)?$", head)
        if m:
            out[field.decode()] = _clean_scalar(m.group(1))
    return out


def _inventory_kernels(section, image_index):
    # Same layout splitting as kernels(), but never substitutes 0 for an absent size counter.
    body = re.search(rb"(?ms)^kernels:[ \t]*\n(.*?)(?=^\S|\Z)", section)
    if not body:
        raise ValueError("Missing .ze_info kernels")
    parts = re.split(rb"(?m)^  - name:[ \t]*", body[1])
    if len(parts) < 2:
        raise ValueError("Empty .ze_info kernels")
    rows = []
    for entry in parts[1:]:
        raw, _, info = entry.partition(b"\n")
        name = raw.decode().strip().strip("'")
        env = re.search(rb"(?ms)^    execution_env:[ \t]*\n(.*?)(?=^    \S|\Z)", info)
        if not name or not env:
            raise ValueError(f"Invalid kernel metadata for {name}")

        def counter(field):
            values = re.findall(rb"(?m)^ +" + field + rb"(?:_mem(?:ory)?)?_size:[ \t]*(\d+)[ \t]*$", env[1])
            return max(map(int, values)) if values else None

        ptmb_pos = info.find(b"per_thread_memory_buffers:")
        if ptmb_pos >= 0:
            ptmb_tail = info[ptmb_pos + len(b"per_thread_memory_buffers:"):]
            ptmb_block = re.split(rb"(?m)^    \S", ptmb_tail, maxsplit=1)[0]
            buffers = re.split(rb"(?m)^[ \t]+- type:", ptmb_block)[1:]
            first_line = ptmb_block.splitlines()[0].strip() if ptmb_block.splitlines() else b""
            # Fail closed on unexpected/flow-style YAML instead of silently reporting clean.
            if not buffers and first_line not in (b"[]", b""):
                spill_fill = None
                thread_buffer = True
            elif not buffers and re.search(rb"\S", ptmb_block) and first_line != b"[]":
                spill_fill = None
                thread_buffer = True
            else:
                spill_fill = 0
                for b in buffers:
                    if re.search(rb"\busage:\s*spill_fill\b", b):
                        amount = re.search(rb"\bsize:\s*(\d+)", b)
                        if not amount:
                            raise ValueError(f"Missing spill allocation size for {name}")
                        spill_fill += int(amount[1])
                thread_buffer = bool(buffers)
        else:
            buffers = []
            spill_fill = 0
            thread_buffer = False
        grf_values = re.findall(rb"(?m)^ +grf_count:[ \t]*(\d+)[ \t]*$", env[1])
        simd_values = re.findall(rb"(?m)^ +simd_size:[ \t]*(\d+)[ \t]*$", env[1])
        row = dict(
            image_index=image_index,
            name=name,
            spill_bytes=counter(b"spill"),
            spill_fill_bytes=spill_fill,
            private_bytes=counter(b"private"),
            scratch_bytes=counter(b"scratch"),
            thread_buffer=thread_buffer,
            simd_size=max(map(int, simd_values)) if simd_values else None,
        )
        if grf_values:
            row["grf_count"] = max(map(int, grf_values))
        rows.append(row)
    return rows


def scan_inventory(path):
    """Schema v2 inventory: per-image metadata plus strict per-variant counters (None if absent)."""
    return _scan_inventory_blob(Path(path).read_bytes(), str(path))


def _scan_inventory_blob(blob, label):
    images, variants = [], []
    for index, section in enumerate(sections(blob)):
        meta = {"image_index": index, "section_sha256": hashlib.sha256(section).hexdigest()}
        meta.update(_image_fields(section))
        rows = _inventory_kernels(section, index)
        meta["variants"] = rows
        images.append(meta)
        variants.extend(rows)
    if not variants:
        raise ValueError(f"No uncompressed Intel AOT kernels in {label}")
    return dict(version=2, schema_version=2, sha256=hashlib.sha256(blob).hexdigest(),
                images=images, variants=variants)


_OCLLOC_BAD_RE = re.compile(r"spill|error\s*:|fatal", re.IGNORECASE)


def _manifest_entries(data):
    """Normalize supported manifest shapes into (targets, reject_unlisted)."""
    reject_unlisted = False
    raw = data
    if isinstance(data, dict):
        reject_unlisted = bool(
            data.get("allow_unlisted") is False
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
        if not isinstance(name, str) or not name:
            raise ValueError(f"Manifest target missing name: {e!r}")
        image_index = e.get("image_index")
        if image_index is not None:
            if isinstance(image_index, bool) or not isinstance(image_index, (int, str)):
                raise ValueError(f"Invalid image_index for {name}")
            image_index = int(image_index)
        count = next((e[k] for k in ("count", "multiplicity", "expected_count") if k in e), 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"Invalid expected count for {name}: {count!r}")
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
        manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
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
    elif ocloc_exit != 0:
        failures.append(f"ocloc exited with nonzero code {ocloc_exit}")

    log_text = log_bytes.decode("utf-8", errors="replace")
    bad_lines = [line.strip() for line in log_text.splitlines() if _OCLLOC_BAD_RE.search(line)]
    if bad_lines:
        preview = "; ".join(bad_lines[:5])
        failures.append(f"ocloc stderr/log has spill or error diagnostics ({len(bad_lines)}): {preview}")

    try:
        inv = _scan_inventory_blob(image_blob, str(image_path))
    except Exception as exc:
        failures.append(f"ze_info inventory failed: {exc}")
        receipt["status"] = "unverified"
        return receipt

    try:
        targets, reject_unlisted = _manifest_entries(manifest_data)
    except (ValueError, TypeError, KeyError) as exc:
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

    if failures:
        confirmed_fail = bool(bad_lines or variant_failures or (ocloc_exit is not None and ocloc_exit != 0))
        receipt["status"] = "unverified" if hard_unverified and not confirmed_fail else "fail"
    else:
        receipt["status"] = "pass"
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--baseline", type=Path, help="Reject new or changed spills vs an AOT image or saved scan JSON")
    parser.add_argument("--strict-g2", action="store_true",
                        help="Strict inventory v2 gate against manifest target variants and ocloc log")
    parser.add_argument("--manifest", type=Path, help="Target variant manifest JSON for --strict-g2")
    parser.add_argument("--ocloc-log", type=Path, help="ocloc stderr/log path for --strict-g2")
    parser.add_argument("--ocloc-exit", type=int, default=None, help="ocloc exit code for --strict-g2")
    args = parser.parse_args()
    if args.strict_g2:
        receipt = strict_g2_receipt(args.image, args.manifest, args.ocloc_log, args.ocloc_exit)
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        raise SystemExit(0 if receipt["status"] == "pass" else 1)
    if args.image is None:
        parser.error("the following arguments are required: image")
    result = scan(args.image)
    if args.baseline:
        reference = (json.loads(args.baseline.read_text()) if args.baseline.suffix == ".json" else scan(args.baseline))
        result["baseline_sha256"] = reference["sha256"]
        result["new_or_changed"] = added_spills(result, reference)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("new_or_changed"):
        raise SystemExit(1)
