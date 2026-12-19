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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--baseline", type=Path, help="Reject new or changed spills vs an AOT image or saved scan JSON")
    args = parser.parse_args()
    result = scan(args.image)
    if args.baseline:
        reference = (json.loads(args.baseline.read_text()) if args.baseline.suffix == ".json" else scan(args.baseline))
        result["baseline_sha256"] = reference["sha256"]
        result["new_or_changed"] = added_spills(result, reference)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("new_or_changed"):
        raise SystemExit(1)
