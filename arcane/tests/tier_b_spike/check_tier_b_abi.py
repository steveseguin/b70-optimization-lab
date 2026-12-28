#!/usr/bin/env python3
"""Compare the kernel argument ABI of two .zebin files built from one SPIR-V module.

The Tier B spike (docs/intel-xe-kernel-blueprint.md, section 2) must show that a compiler upgrade keeps
the argument layout. This reads .ze_info from both files, compares every field a caller or a driver
depends on, and applies the spill gate to both. Pure stdlib, no GPU, no oneAPI.

Two verdicts, because they answer different questions:
  abi_identical            every compared field matches, byte offsets and implicit arguments included
  explicit_args_identical  the arguments a caller sets by index match in index, size, type, address space
                           and source offset; this is all that zeKernelSetArgumentValue relies on

Each compared kernel is validated first: two files that are broken in the same way must not count as equal.

Exit code: 0 identical and no spill, 1 a difference or a spill, 2 unreadable or malformed input.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

import arcane_kernel_gate  # noqa: E402
import arcane_zeinfo  # noqa: E402

PAYLOAD_FIELDS = ("arg_index", "offset", "size", "arg_type", "is_implicit", "source_offset", "addrmode", "addrspace")
EXPLICIT_FIELDS = ("arg_index", "size", "arg_type", "addrmode", "addrspace", "source_offset")
MEMORY_FIELDS = ("spill_mem_size", "private_mem_size", "scratch_mem_size")
ENV_FIELDS = ("grf_count", "simd_size", "slm_size", "barrier_count", "required_work_group_size",
              "offset_to_skip_per_thread_data_load", "inline_data_payload_size", *MEMORY_FIELDS)
# Compiler releases spell the byte counters differently: spill_size, spill_mem_size, spill_memory_size, ...
MEMORY_KEY_RE = re.compile(r"(spill|private|scratch)(?:_\w+)?_size")
# IGC reports register spill of SIMT kernels in prose rather than as a size.
SPILLED_AROUND_RE = re.compile(r"(?i)\bspilled\s+around\s+(\d+)")


def _scalar(text):
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [_scalar(v) for v in inner.split(",")] if inner else []
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return {"true": True, "false": False}.get(text, text)


def parse_yaml(text):
    """Parse the YAML subset ocloc writes: nested maps, lists of maps, scalars and one-line lists."""
    rows = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        if not line.strip() or line in ("---", "...") or line.lstrip().startswith("#"):
            continue
        if "\t" in line[:len(line) - len(line.lstrip())]:
            raise ValueError(f"line {number}: tab indentation")
        rows.append([len(line) - len(line.lstrip()), line.strip(), number])

    def block(i, indent):
        return items(i, indent) if rows[i][1].startswith("- ") else mapping(i, indent)

    def items(i, indent):
        out = []
        while i < len(rows) and rows[i][0] == indent and rows[i][1].startswith("- "):
            # "- key: value" opens a map whose keys line up with the first one.
            body = rows[i][1][2:].lstrip()
            inner = indent + len(rows[i][1]) - len(body)
            if re.match(r"[\w.]+:(\s|$)", body):
                rows[i] = [inner, body, rows[i][2]]
                value, i = mapping(i, inner)
            else:
                value, i = _scalar(body), i + 1
            out.append(value)
        return out, i

    def mapping(i, indent):
        out = {}
        while i < len(rows) and rows[i][0] == indent and not rows[i][1].startswith("- "):
            key, colon, value = rows[i][1].partition(":")
            if not colon or key in out:
                raise ValueError(f"line {rows[i][2]}: expected a new 'key: value'")
            i += 1
            if value.strip():
                out[key] = _scalar(value)
            elif i < len(rows) and (rows[i][0] > indent or (rows[i][0] == indent and rows[i][1].startswith("- "))):
                out[key], i = block(i, rows[i][0])
            else:
                out[key] = None
        return out, i

    if not rows:
        return {}
    document, end = block(0, rows[0][0])
    if end != len(rows):
        raise ValueError(f"line {rows[end][2]}: unexpected indentation")
    return document


def _integer(value, minimum, where):
    """A plain integer >= minimum. Text such as '128 # comment' stays a string in parse_yaml and fails here."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{where}: expected an integer >= {minimum}, got {value!r}")
    return value


def _entries(kernel, section, where):
    rows = kernel.get(section)
    if rows is None:
        return []
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{where}: {section} is not a list of maps")
    return rows


def _check_ranges(rows, where):
    """Every entry needs a type and its own bytes [offset, offset + size)."""
    ranges = []
    for i, row in enumerate(rows):
        at = f"{where}[{i}]"
        if not isinstance(row.get("arg_type"), str) or not row["arg_type"]:
            raise ValueError(f"{at}: missing arg_type")
        ranges.append((_integer(row.get("offset"), 0, f"{at} offset"), _integer(row.get("size"), 1, f"{at} size")))
    ranges.sort()
    for (offset, size), (following, _) in zip(ranges, ranges[1:]):
        if offset + size > following:
            raise ValueError(f"{where}: bytes [{offset}, {offset + size}) overlap the entry at offset {following}")


def _payload(entry, where):
    """One payload argument. Implicit means the driver fills it: it has no caller-visible index."""
    declared = str(entry.get("arg_type", "")).startswith("arg_")
    explicit = declared and entry.get("arg_index") is not None
    if declared and not explicit:
        raise ValueError(f"{where}: {entry['arg_type']} without arg_index")
    if explicit:
        _integer(entry["arg_index"], 0, f"{where} arg_index")
        if entry["arg_type"] == "arg_bypointer":
            for field in ("addrmode", "addrspace"):
                if not isinstance(entry.get(field), str) or not entry[field]:
                    raise ValueError(f"{where}: arg_bypointer without {field}")
    if entry.get("source_offset") is not None:
        _integer(entry["source_offset"], 0, f"{where} source_offset")
    row = {field: entry.get(field) for field in PAYLOAD_FIELDS}
    row["is_implicit"] = not explicit
    return row


def _payload_arguments(kernel, where):
    rows = _entries(kernel, "payload_arguments", where)
    where += " payload_arguments"
    if not rows:
        raise ValueError(f"{where}: missing or empty")
    _check_ranges(rows, where)
    out = [_payload(row, f"{where}[{i}]") for i, row in enumerate(rows)]
    indices = sorted(row["arg_index"] for row in out if not row["is_implicit"])
    if indices != list(range(len(indices))):
        raise ValueError(f"{where}: explicit arg_index values are {indices}, expected 0..n-1 once each")
    return out


def _spill_fill_bytes(buffers, where):
    """Bytes of the buffers IGC marks for register spill: usage spill_fill or spill_fill_space."""
    total = 0
    for i, buffer in enumerate(buffers):
        at = f"{where} per_thread_memory_buffers[{i}]"
        size = _integer(buffer.get("size"), 1, f"{at} size")
        usage = buffer.get("usage")
        if not isinstance(usage, str) or not usage:
            raise ValueError(f"{at}: missing usage")
        if usage.startswith("spill_fill"):
            total += size
    return total


def _normalize(kernel, where):
    """The compared ABI of one kernel, or ValueError when its metadata is incomplete or contradictory."""
    env = kernel.get("execution_env")
    if not isinstance(env, dict):
        raise ValueError(f"{where}: missing execution_env")
    for field in ("grf_count", "simd_size"):
        _integer(env.get(field), 1, f"{where} {field}")
    memory = dict.fromkeys(("spill", "private", "scratch"), 0)
    for key, value in env.items():
        match = MEMORY_KEY_RE.fullmatch(key)
        if match:
            memory[match[1]] = max(memory[match[1]], _integer(value, 0, f"{where} {key}"))
    per_thread = _entries(kernel, "per_thread_payload_arguments", where)
    _check_ranges(per_thread, f"{where} per_thread_payload_arguments")
    buffers = _entries(kernel, "per_thread_memory_buffers", where)
    spill_fill = _spill_fill_bytes(buffers, where)
    normalized = {field: env.get(field) for field in ENV_FIELDS}
    normalized.update(spill_mem_size=memory["spill"] + spill_fill, private_mem_size=memory["private"],
                      scratch_mem_size=memory["scratch"])
    return {
        "payload_arguments": _payload_arguments(kernel, where),
        "binding_table_indices": _entries(kernel, "binding_table_indices", where),
        "per_thread_payload_arguments": per_thread,
        "execution_env": normalized,
        "per_thread_memory_buffers": buffers,
        "spill_fill_bytes": spill_fill,
    }


def load_kernels(path, only=()):
    """Return {kernel name: normalized ABI} for the kernels in a .zebin, or for those named in `only`."""
    path = Path(path)
    names, found = set(), {}
    for section in arcane_zeinfo.sections(path.read_bytes()):
        document = parse_yaml(section.decode("utf-8").rstrip("\0"))
        if not isinstance(document, dict):
            raise ValueError(f"{path.name}: .ze_info is not a map")
        for kernel in _entries(document, "kernels", path.name):
            name = kernel.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"{path.name}: kernel without a name")
            if name in names:
                raise ValueError(f"{path.name}: kernel {name} appears twice")
            names.add(name)
            if not only or name in only:
                found[name] = _normalize(kernel, f"{path.name}: {name}")
    if not names:
        raise ValueError(f"{path.name}: no Intel GPU kernels")
    return found


def _order(entry):
    index = entry.get("arg_index")
    return (index is None, index if index is not None else 0, str(entry.get("arg_type")),
            json.dumps(entry, sort_keys=True))


def _compare_lists(kernel, section, a, b):
    """Match entries by argument index, or by type when there is none, so one insertion is one diff."""
    def keyed(entries):
        out = {}
        for entry in sorted(entries, key=_order):
            index = entry.get("arg_index")
            base = f"arg{index}" if index is not None else str(entry.get("arg_type"))
            key, n = base, 1
            while key in out:
                n += 1
                key = f"{base}#{n}"
            out[key] = entry
        return out

    left, right = keyed(a), keyed(b)
    diffs = []
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            diffs.append(dict(kernel=kernel, section=section, entry=key, field="present",
                              a=key in left, b=key in right))
            continue
        for field in sorted(left[key].keys() | right[key].keys()):
            va, vb = left[key].get(field), right[key].get(field)
            if va != vb:
                diffs.append(dict(kernel=kernel, section=section, entry=key, field=field, a=va, b=vb))
    return diffs


def _explicit(kernel):
    rows = [a for a in kernel["payload_arguments"] if not a["is_implicit"]]
    return sorted(([a[f] for f in EXPLICIT_FIELDS] for a in rows), key=lambda r: r[0])


def spill_failures(label, kernels):
    out = []
    for name, kernel in sorted(kernels.items()):
        env = kernel["execution_env"]
        for field in MEMORY_FIELDS:
            if env[field]:
                out.append(dict(source=label, kernel=name, field=field, bytes=env[field]))
        if kernel["per_thread_memory_buffers"]:
            out.append(dict(source=label, kernel=name, field="per_thread_memory_buffers",
                            bytes=sum(b["size"] for b in kernel["per_thread_memory_buffers"])))
    return out


def log_failures(path):
    """Spill reports in an ocloc log. ocloc writes some of them to stdout, so log both streams."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    hits = [h for h in arcane_kernel_gate.parse_ocloc_log(text, str(path)) if h["bytes"] > 0]
    for number, line in enumerate(text.splitlines(), 1):
        match = SPILLED_AROUND_RE.search(line)
        if match and int(match[1]) > 0:
            hits.append(dict(source=str(path), line=number, bytes=int(match[1]), text=line.strip()))
    return hits


def compare(path_a, path_b, label_a="a", label_b="b", only=(), ocloc_logs=()):
    a, b = load_kernels(path_a, only), load_kernels(path_b, only)
    for label, kernels in ((label_a, a), (label_b, b)):
        missing = sorted(set(only) - kernels.keys())
        if missing:
            raise ValueError(f"{label}: kernel not found: {', '.join(missing)}")

    diffs = [dict(kernel=name, section="kernels", entry=name, field="present", a=name in a, b=name in b)
             for name in sorted(a.keys() ^ b.keys())]
    explicit_same = not diffs
    for name in sorted(a.keys() & b.keys()):
        ka, kb = a[name], b[name]
        for section in ("payload_arguments", "binding_table_indices", "per_thread_payload_arguments"):
            diffs += _compare_lists(name, section, ka[section], kb[section])
        for field in ENV_FIELDS:
            va, vb = ka["execution_env"][field], kb["execution_env"][field]
            if va != vb:
                diffs.append(dict(kernel=name, section="execution_env", entry="", field=field, a=va, b=vb))
        if ka["per_thread_memory_buffers"] != kb["per_thread_memory_buffers"]:
            diffs.append(dict(kernel=name, section="per_thread_memory_buffers", entry="", field="buffers",
                              a=ka["per_thread_memory_buffers"], b=kb["per_thread_memory_buffers"]))
        explicit_same &= _explicit(ka) == _explicit(kb)

    spills = spill_failures(label_a, a) + spill_failures(label_b, b)
    for log in ocloc_logs:
        spills += log_failures(log)
    return {
        "ok": not diffs and not spills,
        "abi_identical": not diffs,
        "explicit_args_identical": explicit_same,
        "spill_gate_ok": not spills,
        "a": {"label": label_a, "file": Path(path_a).name},
        "b": {"label": label_b, "file": Path(path_b).name},
        "diffs": diffs,
        "spills": spills,
        "kernels": {name: {label_a: a.get(name), label_b: b.get(name)} for name in sorted(a.keys() | b.keys())},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zebin_a", type=Path)
    parser.add_argument("zebin_b", type=Path)
    parser.add_argument("--label-a", default="a")
    parser.add_argument("--label-b", default="b")
    parser.add_argument("--kernel", action="append", default=[], help="Compare only this kernel (repeatable)")
    parser.add_argument("--ocloc-log", action="append", default=[], type=Path,
                        help="ocloc stdout+stderr to scan for spill reports (repeatable)")
    parser.add_argument("--json", type=Path, help="Also write the report here")
    args = parser.parse_args(argv)
    if args.label_a == args.label_b:
        parser.error("the two labels must differ")
    try:
        report = compare(args.zebin_a, args.zebin_b, args.label_a, args.label_b, args.kernel, args.ocloc_log)
    except (OSError, ValueError, KeyError, struct.error) as error:
        report = {"ok": False, "abi_identical": False, "spill_gate_ok": False, "diffs": [],
                  "error": f"{type(error).__name__}: {error}"}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    return 2 if "error" in report else 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
