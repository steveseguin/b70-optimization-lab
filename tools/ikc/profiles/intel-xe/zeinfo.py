# SPDX-License-Identifier: Apache-2.0
"""Compare register spill metadata in uncompressed Intel GPU AOT images.

Read the execution environment in each .ze_info kernel entry. Compiler
versions differ in how they spell the byte counters. A private array or
single-space scratch allocation alone does not establish a register spill.
"""
from collections import Counter
import hashlib
from pathlib import Path
import re
import struct

from ...common import number


def sections(blob):
    """Find the .ze_info sections of embedded 64-bit little-endian zebins."""
    for elf in re.finditer(rb"\x7fELF\x02\x01\x01", blob):
        base = elf.start()
        # e_machine EM_INTELGT
        if len(blob) - base < 20 or struct.unpack_from("<H", blob, base + 18)[0] != 205:
            continue
        if len(blob) - base < 64:
            raise ValueError("Truncated Intel GPU ELF header")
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


def _uint(text, field):
    if not re.fullmatch(rb"[0-9]+", text):
        raise ValueError(f"invalid {field}: {text!r}")
    return int(text)


def _items(block, name):
    """Split a YAML block sequence at its own indentation, never a nested dash."""
    match = re.search(rb"(?m)^( +)- +", block)
    if not match or block[:match.start()].strip():
        raise ValueError(f"missing or malformed {name} sequence")
    parts = re.split(rb"(?m)^" + match[1] + rb"- +", block)[1:]
    for part in parts:
        if name == "kernels" and re.search(rb"(?m)^ +- +name:", part):
            raise ValueError(f"inconsistent {name} indentation")
        yield part


def _block(info, key, required=False):
    matches = list(re.finditer(rb"(?m)^( +)" + key + rb":[ \t]*(.*)$", info))
    if not matches and not required:
        return None
    if len(matches) != 1:
        raise ValueError(f"missing or repeated {key.decode()}")
    m = matches[0]
    if m[2].strip():
        if not required and m[2].strip() == b"[]":
            return None
        raise ValueError(f"unsupported inline {key.decode()}")
    # A sibling ends the mapping. YAML also allows indentless sequences.
    end = rb"(?m)^ {0,%d}(?!- )\S" % len(m[1])
    return re.split(end, info[m.end():], maxsplit=1)[0]


def _fields(block):
    fields = {}
    for line in block.splitlines():
        if not line.strip():
            continue
        key, sep, value = line.strip().partition(b":")
        key = key.strip()
        if not sep or not key or key in fields:
            raise ValueError(f"malformed or duplicate metadata field: {key!r}")
        fields[key] = value.strip()
    return fields


def _metric(value, omitted=False):
    if value is None and not omitted:
        return dict(value=None, status="unsupported")
    return dict(value=0 if omitted else value, status="pass",
                source="omitted_zero_in_valid_metadata" if omitted else "metadata")


def _inventory_kernels(section, image_index):
    section = section.replace(b"\r\n", b"\n").rstrip(b"\0")
    body = re.search(rb"(?ms)^kernels:[ \t]*\n(.*?)(?=^\S|\Z)", section)
    if not body:
        raise ValueError("Missing .ze_info kernels")
    rows, names = [], set()
    for entry in _items(body[1], "kernels"):
        raw, _, info = entry.partition(b"\n")
        name = _clean_scalar(raw[5:]) if raw.startswith(b"name:") else ""
        if not name or name in names:
            raise ValueError(f"missing or duplicate kernel name {name!r} in image {image_index}")
        names.add(name)
        env = _fields(_block(info, b"execution_env", required=True))
        row = dict(image_index=image_index, name=name)
        metrics = row["metrics"] = {}
        for key in ("simd_size", "grf_count", "slm_size", "barrier_count"):
            value = _uint(env[key.encode()], key) if key.encode() in env else None
            if value is not None or key == "simd_size":
                row[key] = value
            metrics[key] = _metric(value)
        if b"required_work_group_size" in env:
            dims = env[b"required_work_group_size"]
            if not re.fullmatch(rb"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]", dims):
                raise ValueError("invalid required_work_group_size")
            row["required_work_group_size"] = list(map(int, dims[1:-1].split(b",")))
        valid = bool(row["simd_size"])
        for field in ("spill", "private", "scratch"):
            keys = [k for k in env if re.fullmatch(field.encode() + rb"(?:_mem(?:ory)?)?_size", k)]
            value = max((_uint(env[k], field) for k in keys), default=None)
            # Preserve raw v2 values for consumers requiring explicitly emitted counters.
            row[field + "_bytes"] = value
            metrics[field + "_bytes"] = _metric(value, omitted=valid and value is None)

        buffers = _block(info, b"per_thread_memory_buffers")
        spill_fill = 0
        if buffers is not None:
            for item in _items(buffers, "per_thread_memory_buffers"):
                buf = _fields(item)
                if not buf.get(b"type") or not buf.get(b"usage"):
                    raise ValueError(f"incomplete thread buffer for {name}")
                size = _uint(buf.get(b"size", b""), "thread buffer size")
                if _clean_scalar(buf[b"usage"]) in ("spill_fill", "spill_fill_space"):
                    spill_fill += size
        row.update(thread_buffer=buffers is not None, spill_fill_bytes=spill_fill)
        metrics["spill_fill_bytes"] = _metric(spill_fill, omitted=valid and buffers is None)
        metrics["ptmb"] = _metric(row["thread_buffer"])
        rows.append(row)
    return rows


def kernels(section):
    for row in _inventory_kernels(section, 0):
        if not row["simd_size"]:
            raise ValueError(f"invalid simd_size for {row['name']}")
        yield {key: row[key] if row[key] is not None else 0 for key in
               ("name", "spill_bytes", "spill_fill_bytes", "private_bytes", "scratch_bytes", "thread_buffer")}


def scan_inventory(path):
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


def scan(path):
    blob = Path(path).read_bytes()
    rows, images = [], 0
    for index, section in enumerate(sections(blob)):
        images += 1
        rows.extend(dict(row, image_index=index) for row in kernels(section))
    if not rows:
        raise ValueError(f"No uncompressed Intel AOT kernels in {path}")
    spills = [r for r in rows if r["spill_bytes"] or r["spill_fill_bytes"]]
    # Keep the v1 aggregate fields, persisting identities even for non-spilling allocations.
    resources = [r for r in rows if r["scratch_bytes"] or r["private_bytes"] or r["thread_buffer"]]
    return dict(sha256=hashlib.sha256(blob).hexdigest(), images=images, kernels=len(rows),
                spills=len(spills), spill_kernels=spills, resource_kernels=resources,
                private_kernels=sum(bool(r["private_bytes"]) for r in rows),
                thread_buffer_kernels=sum(r["thread_buffer"] for r in rows))


def validate_report(r):
    """Accept legacy aggregate scan reports only. Never coerce an inventory into one."""
    if not isinstance(r, dict) or not isinstance(r.get("sha256"), str) or not r["sha256"].strip():
        raise ValueError("missing scan report sha256")
    for key in ("schema_version", "version"):
        if key in r and (type(r[key]) is not int or r[key] != 1):
            raise ValueError("expected a v1 scan report")
    if "variants" in r or ("schema" in r and str(r["schema"]) not in ("v1", "1")):
        raise ValueError("unknown report schema")
    for key in ("images", "kernels", "spills", "private_kernels", "thread_buffer_kernels"):
        number(r.get(key), key, integer=True, positive=key in ("images", "kernels"))
        if r[key] > r["kernels"]:
            raise ValueError(f"{key} exceeds total kernels")
    allocations = {}
    for group in ("spill_kernels", "resource_kernels"):
        if group == "resource_kernels" and group not in r:
            continue
        rows = r.get(group)
        if not isinstance(rows, list) or len(rows) > r["kernels"]:
            raise ValueError(f"invalid {group}")
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"].strip():
                raise ValueError("invalid kernel name")
            idx = number(row.get("image_index", 0), "image_index", integer=True)
            identity = (row["name"], idx)
            if idx >= r["images"] or identity in seen:
                raise ValueError(f"invalid or duplicate kernel {identity}")
            seen.add(identity)
            for field in ("spill_bytes", "spill_fill_bytes", "private_bytes", "scratch_bytes"):
                if field in row or group == "resource_kernels" or field.startswith("spill"):
                    number(row.get(field), field, integer=True)
            if type(row.get("thread_buffer", False)) is not bool or (
                    group == "resource_kernels" and "thread_buffer" not in row):
                raise ValueError("invalid thread_buffer")
            if group == "spill_kernels" and not (row["spill_bytes"] or row["spill_fill_bytes"]):
                raise ValueError("zero spill entry")
            if group == "resource_kernels" and not (
                    row["scratch_bytes"] or row["private_bytes"] or row["thread_buffer"]):
                raise ValueError("empty resource entry")
            if identity in allocations and allocations[identity] != row:
                raise ValueError(f"conflicting counters for {identity}")
            allocations[identity] = row
        if group == "resource_kernels":
            for label, field in (("private_kernels", "private_bytes"), ("thread_buffer_kernels", "thread_buffer")):
                if sum(bool(e.get(field)) for e in rows) != r[label]:
                    raise ValueError(f"inconsistent {label}")
    if len(r["spill_kernels"]) != r["spills"]:
        raise ValueError("inconsistent spills")
    if len(allocations) > r["kernels"] or sum(
            bool(e["spill_bytes"] or e["spill_fill_bytes"]) for e in allocations.values()) != r["spills"]:
        raise ValueError("inconsistent kernel inventory")
    if "resource_kernels" in r:
        for row in r["spill_kernels"]:
            if any(row.get(k) for k in ("scratch_bytes", "private_bytes", "thread_buffer")) and (
                    row not in r["resource_kernels"]):
                raise ValueError("missing resource entry for spilling kernel")
    return r


def added_spills(report, baseline):
    """Compare identities and multiplicity. Preserve the original triples for spills."""
    for r in (report, baseline):
        validate_report(r)

    def counts(r):
        return Counter((e["name"], e["spill_bytes"], e["spill_fill_bytes"], e.get("image_index", 0))
                       for e in r["spill_kernels"])

    changes = [t[:3] for t in sorted((counts(report) - counts(baseline)).elements())]
    for key, total in (("private_bytes", "private_kernels"), ("thread_buffer", "thread_buffer_kernels"),
                       ("scratch_bytes", None)):
        def resources(r):
            return Counter((e["name"], key, e[key], e.get("image_index", 0))
                           for e in r.get("resource_kernels", r["spill_kernels"]) if e.get(key))
        changes.extend(sorted((resources(report) - resources(baseline)).elements()))
        if total and report[total] > baseline[total] and "resource_kernels" not in report:
            changes.append(("aggregate", total, report[total]))
    return changes
