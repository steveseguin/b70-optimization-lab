#!/usr/bin/env python3
"""Arcane D17. Check one selected group before launching anything.

Offline examples:
  python intel_gpu_preflight.py --binary arcane-g21 --inventory devices.json --json
  python intel_gpu_preflight.py --target bmg_g21 --pci-id 8086:e20b --subgroups 16,32 --slm-bytes 131072
  python intel_gpu_preflight.py --binary arcane_dev --target spir64 --inventory devices.json --cards 2 --kernel mla

--probe explicitly queries Level Zero metadata. No context, allocations, IPC imports
or kernels are created. Otherwise all input is offline. A declared-only image is a
plan. Exit codes: 0 checks pass, 1 incompatible or insufficient evidence, 2 bad
input/probe, 3 compatible plan without binary evidence. No verdict certifies parity.
"""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import mmap
import struct
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))
from b70_cli.gpu_profiles import UNKNOWN, match_gpu

# docs/intel-gpu-support-matrix.md, "Shared local memory". Bytes per work-group.
SLM = {"gdn4": 76992, "gdn8": 93376, "gdn16": 126144, "mla": 64160, "hc": 32768}
TARGETS = ("bmg_g31", "bmg_g21", "lnl_m", "spir64")
IPC = ("zeMemGetIpcHandle", "zeMemOpenIpcHandle", "zeMemCloseIpcHandle")


def target(value):
    name = value.removeprefix("intel_gpu_")
    if name not in TARGETS:
        raise ValueError(f"unknown target {value!r}, expected {', '.join(TARGETS)}")
    return name


# Inspect the linked oneAPI 64-bit SYCL wrapper, never execute the candidate.
# Resolve virtual addresses only inside file-backed sections. Reject unsupported
# layouts instead of guessing from filenames, build flags or stray target strings.
def sections(data):
    if data[:6] == b"\x7fELF\x02\x01":
        base, = struct.unpack_from("<Q", data, 40)
        stride, count, names = struct.unpack_from("<HHH", data, 58)
        if stride != 64 or names >= count or base + stride * count > len(data):
            raise ValueError("invalid ELF sections")
        strings, size = struct.unpack_from("<QQ", data, base + stride * names + 24)
        if strings + size > len(data):
            raise ValueError("truncated ELF string table")
        for i in range(count):
            pos, kind, flags, addr, start, n = struct.unpack_from("<IIQQQQ", data, base + stride*i)
            if kind == 1 and flags & 2 and n:  # allocated SHT_PROGBITS
                if start + n > len(data) or pos >= size:
                    raise ValueError("truncated ELF section")
                yield data[strings+pos:strings+min(size, pos+64)].split(b"\0")[0], addr, start, n
    elif data[:2] == b"MZ":
        pe, = struct.unpack_from("<I", data, 60)
        if data[pe:pe+4] != b"PE\0\0" or data[pe+24:pe+26] != b"\x0b\x02":
            raise ValueError("expected PE32+")
        count, = struct.unpack_from("<H", data, pe + 6)
        size, = struct.unpack_from("<H", data, pe + 20)
        base, = struct.unpack_from("<Q", data, pe + 48)
        for i in range(count):
            name, _, rva, n, start = struct.unpack_from("<8sIIII", data, pe+24+size+i*40)
            if start + n > len(data):
                raise ValueError("truncated PE section")
            if n:
                yield name.rstrip(b"\0"), base+rva, start, n
    else:
        raise ValueError("expected an ELF64 or PE32+ engine")


def embedded_images(data):
    table = list(sections(data))

    def offset(addr, size):
        for _, va, start, n in table:
            if 0 < size <= n and va <= addr <= va+n-size:
                return start + addr-va
        raise ValueError("invalid SYCL image address or extent")

    def label(addr, text):
        pos = offset(addr, len(text)+1)
        return data[pos:pos+len(text)+1] == text + b"\0"

    def records(first, last, width):
        n = last - first
        if n <= 0 or n % width or n // width > 4096:
            raise ValueError("invalid SYCL property range")
        start = offset(first, n)
        return range(start, start+n, width)

    def compile_target(begin, end):
        for pos in records(begin, end, 24):
            group, first, last = struct.unpack_from("<3Q", data, pos)
            if not label(group, b"SYCL/device requirements"):
                continue
            for item in records(first, last, 32):
                key, value, kind, size = struct.unpack_from("<4Q", data, item)
                if not label(key, b"compile_target"):
                    continue
                # SYCL byte-array property: uint64 bit count, then raw UTF-8.
                start = offset(value, size)
                if kind != 2 or not 8 < size <= 128 or struct.unpack_from("<Q", data, start)[0] != (size-8)*8:
                    raise ValueError("invalid SYCL compile_target property")
                raw = data[start+8:start+size].decode("ascii")
                if not raw.startswith("intel_gpu_") or raw == "intel_gpu_spir64":
                    raise ValueError(f"unexpected AOT target {raw!r}")
                return target(raw)
        raise ValueError("AOT image lacks a compile_target property")

    images, listed = {}, set()
    for name, _, start, size in table:
        if name == b".tgtimg":
            if size % 16:
                raise ValueError("malformed .tgtimg")
            listed.update(struct.iter_unpack("<QQ", data[start:start+size]))
        if name not in (b".rodata", b".rdata", b".data.rel.ro", b".data"):
            continue
        # SYCL v3 descriptor, offload kind 4. Follow image pointers and the
        # device requirements belonging to this descriptor, including fat builds.
        pos, stop = start, start+size
        while (pos := data.find(b"\x03\x00\x04\x00\x00\x00\x00\x00", pos, stop)) >= 0:
            if pos+80 > stop:
                break
            spec, _, _, first, last, _, _, props, end = struct.unpack_from("<9Q", data, pos+8)
            pos += 8
            try:
                jit = label(spec, b"spir64")
                if not jit and not label(spec, b"spir64_gen"):
                    continue
            except ValueError:
                continue  # an unrelated constant
            length = last-first
            payload = offset(first, length)
            if jit:
                if length < 20 or length % 4 or data[payload:payload+4] != b"\x03\x02#\x07":
                    raise ValueError("spir64 descriptor lacks SPIR-V payload")
                image = "spir64"
            else:
                if (length < 64 or data[payload:payload+6] != b"\x7fELF\x02\x01"
                        or struct.unpack_from("<H", data, payload+18)[0] != 205):
                    raise ValueError("spir64_gen descriptor lacks IntelGT ELF payload")
                image = compile_target(props, end)
            if images.setdefault((first, length), image) != image:
                raise ValueError("conflicting SYCL image targets")
    if not images or (listed and listed != set(images)):
        raise ValueError("unrecognized or incomplete SYCL image table")
    return dict(sorted(Counter(images.values()).items()))


def inspect_binary(path):
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        counts = embedded_images(data)
        return {"source": "binary", "path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                "image_counts": counts}


# Level Zero ze_api.h. The optional metadata path deliberately does not load a
# driver at import time. ctypes handles are wrapped as pointers, including on x64.
U, Q, Ptr = C.c_uint32, C.c_uint64, C.c_void_p
HEADER = [("stype", U), ("pNext", Ptr)]


class Driver(C.Structure):
    _fields_ = HEADER + [("uuid", C.c_ubyte*16), ("version", U)]


class Device(C.Structure):
    _fields_ = HEADER + [
        ("type", U), ("vendor", U), ("device", U), ("flags", U), ("subdevice", U),
        ("clock", U), ("max_alloc", Q), ("geometry", U*7), ("timer", Q),
        ("timestamp_bits", U*2), ("uuid", C.c_ubyte*16), ("name", C.c_char*256)]


class Compute(C.Structure):
    _fields_ = HEADER + [("group_limits", U*7), ("slm", U), ("count", U), ("sizes", U*8)]


class Memory(C.Structure):
    _fields_ = HEADER + [("flags", U), ("clock", U), ("width", U), ("size", Q), ("name", C.c_char*256)]


class PCI(C.Structure):
    _fields_ = HEADER + [("domain", U), ("bus", U), ("device", U), ("function", U),
                        ("generation", U), ("width", U), ("bandwidth", Q)]


def probe_level_zero():
    lib = C.CDLL("ze_loader.dll" if sys.platform == "win32" else "libze_loader.so.1")

    def call(name, *args):
        code = getattr(lib, name)(*args)
        if code:
            raise ValueError(f"{name} failed (0x{code & 0xffffffff:08x})")

    def array(name, *args, item=Ptr):
        count = U()
        call(name, *args, C.byref(count), None)
        if count.value > 4096:
            raise ValueError(f"unexpected count from {name}")
        if not count.value:
            return []
        values = (item * count.value)()
        if item is Memory:
            for value in values:
                value.stype = 7
        call(name, *args, C.byref(count), values)
        return values[:count.value]

    call("zeInit", 1)  # ZE_INIT_FLAG_GPU_ONLY
    rows, handles, pairs = [], [], []
    for driver in array("zeDriverGet"):
        info = Driver(1)
        call("zeDriverGetProperties", Ptr(driver), C.byref(info))
        for value in array("zeDeviceGet", Ptr(driver)):
            handle, dev = Ptr(value), Device(3)
            call("zeDeviceGetProperties", handle, C.byref(dev))
            if dev.type != 1:
                continue
            compute, pci = Compute(4), PCI(0x10008)
            call("zeDeviceGetComputeProperties", handle, C.byref(compute))
            slot = None
            if hasattr(lib, "zeDevicePciGetPropertiesExt") and not lib.zeDevicePciGetPropertiesExt(handle, C.byref(pci)):
                slot = f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.{pci.function}"
            memory = array("zeDeviceGetMemoryProperties", handle, item=Memory)
            rows.append({"index": len(rows), "pci_id": f"{dev.vendor:04x}:{dev.device:04x}", "pci_slot": slot,
                         "name": dev.name.decode(errors="replace"), "driver": str(info.version),
                         "subgroup_sizes": list(compute.sizes[:compute.count]), "slm_bytes": compute.slm,
                         "global_mem_bytes": sum(m.size for m in memory) if memory else None})
            handles.append(handle)
    for i, j in permutations(range(len(handles)), 2):
        access = C.c_uint8()
        rc = lib.zeDeviceCanAccessPeer(handles[i], handles[j], C.byref(access))
        pairs.append({"from": i, "to": j, "can_access": None if rc else bool(access.value),
                      "error": f"0x{rc & 0xffffffff:08x}" if rc else None})
    return {"devices": rows, "pairs": pairs, "ipc_symbols": all(hasattr(lib, api) for api in IPC),
            "platform": sys.platform}


def csv_ints(value):
    values = [int(v) for v in value.split(",")]
    if min(values) < 0 or len(values) != len(set(values)):
        raise ValueError("expected distinct non-negative integers")
    return values


def check_group(inventory, cards, targets, kernels):
    """Compare measured or supplied limits with the selected Arcane paths."""
    if not isinstance(inventory, dict) or not isinstance(inventory.get("devices"), list):
        raise ValueError("inventory must contain a devices array")
    devices = {}
    for row in inventory["devices"]:
        idx = row.get("index") if isinstance(row, dict) else None
        if type(idx) is not int or idx < 0 or idx in devices:
            raise ValueError("expected unique non-negative device indices")
        devices[idx] = row
    selected = cards if cards is not None else list(devices)
    if not selected or not set(selected).issubset(devices):
        raise ValueError("no devices or selected card absent from inventory")

    issues, checked = [], []
    for idx in selected:
        row = devices[idx]
        profile = match_gpu(row.get("pci_id"))
        slm, widths = row.get("slm_bytes", 0), row.get("subgroup_sizes", [])
        if type(slm) is not int or not isinstance(widths, list) or any(type(n) is not int for n in widths):
            raise ValueError(f"card {idx} needs integer slm_bytes and an array of subgroup_sizes")
        native = target(profile.build_target)
        image = native if native in targets else "spir64" if "spir64" in targets else None
        if profile is UNKNOWN or not profile.dpas:
            issues.append(f"card {idx} lacks a known Intel DPAS profile")
        elif not image:
            issues.append(f"card {idx} requires {native} or spir64")
        if 16 not in widths:
            issues.append(f"card {idx} lacks subgroup width 16")
        for name in kernels:
            if min(slm, profile.slm_bytes) < SLM[name]:
                issues.append(f"card {idx} requires {SLM[name]} bytes of SLM for {name}")
        checked.append({**row, "profile": profile.key, "image": image})
    return {"devices": checked, "kernels": kernels, "issues": issues}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inventory", type=Path, help="JSON with devices indexed as in probe_level_zero()")
    source.add_argument("--probe", action="store_true", help="explicitly query Level Zero metadata")
    source.add_argument("--pci-id", help="single Intel device ID, e.g. 8086:e20b")
    parser.add_argument("--subgroups", type=csv_ints)
    parser.add_argument("--slm-bytes", type=int)
    parser.add_argument("--cards", type=csv_ints, help="comma-separated device indices, default all")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--target", help="require a specific image or xe2_fat")
    parser.add_argument("--kernel", action="append", choices=SLM, help="repeat to check multiple kernels, default all")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.binary and not args.target:
        parser.error("supply --binary or --target")
    if args.pci_id is None and (args.subgroups is not None or args.slm_bytes is not None):
        parser.error("--subgroups and --slm-bytes require --pci-id")
    try:
        required = ({"bmg_g21", "bmg_g31"} if args.target == "xe2_fat" else
                    {target(args.target)} if args.target else set())
        binary = inspect_binary(args.binary) if args.binary else None
        images = set(binary["image_counts"]) if binary else required
        if args.inventory:
            inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        elif args.probe:
            inventory = probe_level_zero()
        else:
            inventory = {"devices": [{"index": 0, "pci_id": args.pci_id, "slm_bytes": args.slm_bytes or 0,
                                      "subgroup_sizes": args.subgroups or []}]}
        report = check_group(inventory, args.cards, required or images, args.kernel or list(SLM))
        if required - images:
            report["issues"].append(f"missing binary images: {', '.join(sorted(required - images))}")
    except (OSError, ValueError, struct.error, AttributeError) as exc:
        parser.error(str(exc))
    code = 1 if report["issues"] else 0 if binary else 3
    report.update(status={0: "pass", 1: "incompatible", 3: "plan only"}[code], binary=binary)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(report["status"])
        for row in report["devices"]:
            print(f"card {row['index']}  {row['profile']}  {row['image'] or 'no matching image'}")
        for issue in report["issues"]:
            print(issue)
    return code


if __name__ == "__main__":
    sys.exit(main())
