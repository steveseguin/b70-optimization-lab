#!/usr/bin/env python3
"""Partition Linux icpx AOT objects before the expensive SPIR-V/IGC step.

All host code stays in its original family. For each target use the compiler's
kernel inventory and the same weak ODR resolution order as the static link.
A kernel and its reachable device functions travel together. There are no
device imports between DSOs. The common object's empty host part deliberately
exports nothing, but icpx still emits its normal SYCL registration constructor.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile


def reuse_enabled():
    # Match build.sh's opt-in object/link reuse, including fresh toolchain A/B.
    return os.environ.get("B70_REUSE_OBJ", "0") == "1"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def weak_kernels(run, bc):
    # icpx 2026.1 emits named and lambda kernels as weak Itanium type names.
    # Cross-check against sycl-post-link before depending on that convention.
    names = set()
    for line in run("llvm-nm", "--defined-only", bc).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "W" and fields[2].startswith("_ZTS"):
            names.add(fields[2])
    return names


def inventory(run, bc, cache):
    # Cache the compiler's census separately so editing one TU doesn't run
    # sycl-post-link on the other six. A modified symbol list invalidates it.
    names = weak_kernels(run, bc)
    if not names or any(not re.fullmatch(r"_ZTS[A-Za-z0-9_.$]+", n) for n in names):
        raise ValueError(f"unsupported SYCL kernel names in {bc}")
    key = digest(bc) + " " + sha256("\n".join(sorted(names)).encode()).hexdigest()
    if not reuse_enabled() or not cache.is_file() or cache.read_text() != key:
        table = bc.with_suffix(".table")
        run("sycl-post-link", "-symbols", "-emit-only-kernels-as-entry-points", "-o", table, bc)
        header, *rows = table.read_text().splitlines()
        if header != "[Code|Symbols]":
            raise ValueError(f"unexpected SYCL table format: {header}")
        entries = [name for row in rows for name in Path(row.split("|")[1]).read_text().splitlines()]
        if sorted(entries) != sorted(names):
            raise ValueError(f"SYCL entry points differ from weak ODR symbols in {bc}")
        cache.write_text(key)
    return names


def partition(entries):
    counts = Counter(n for names in entries.values() for n in names)
    common = {n for n, count in counts.items() if count > 1}
    return {"common": common, **{f: names - common for f, names in entries.items()}}


def select(run, kernels, inputs, output):
    # llvm-link --only-needed follows references from its first module. Take
    # addresses only (opaque pointers), never call or wrap a kernel. The unused
    # non-entry function is discarded by sycl-post-link. Keep the real kernel
    # signatures, attributes, parameter metadata and source IDs from the TUs.
    if not kernels:
        raise ValueError(f"empty device partition: {output}")
    names = sorted(kernels)
    roots = output.with_suffix(".ll")
    roots.write_text(
        'target triple = "spir64_gen-unknown-unknown"\n'
        + "".join(f"declare spir_kernel void @{n}()\n" for n in names)
        + "define void @select_entries(ptr %p) {\n"
        + "".join(f"store ptr @{n}, ptr %p\n" for n in names)
        + "ret void }\n")
    run("llvm-link", "--only-needed", roots, *inputs, "-o", output)
    if weak_kernels(run, output) != kernels:
        raise ValueError(f"missing or unexpected kernels after device selection: {output}")


def prepare(compiler, objects, out, tmp, families):
    def run(tool, *args):
        return subprocess.check_output([compiler / "bin/compiler" / tool, *args], text=True)

    bundler = "clang-offload-bundler"
    targets = None
    for family, obj in objects.items():
        bundles = run(bundler, "-type=o", f"-input={obj}", "-list").splitlines()
        host = [t for t in bundles if t.startswith("host-")]
        device = [t for t in bundles if t.startswith("sycl-spir64_gen-")]
        if len(host) != 1 or not device or len(bundles) != 1 + len(device):
            raise ValueError(f"unsupported icpx offload targets for {obj}: {bundles}")
        if targets is not None and targets != host + device:
            raise ValueError(f"mixed offload targets for {obj}")
        targets = host + device
        run(bundler, "-type=o", "-targets=" + ",".join(targets), "-unbundle", f"-input={obj}",
            f"-output={tmp}/{family}.host.o", *(f"-output={tmp}/{family}.{t}.bc" for t in device))

        # Unbundling leaves the old device symbol index in the host ELF.
        # Let the bundler regenerate just one .tgtsym for the selected kernels.
        run("llvm-objcopy", "--remove-section=.tgtsym", tmp / f"{family}.host.o")

    subprocess.run([compiler / "bin/icpx", "-fno-sycl", "-fPIC", "-x", "c++", "-c", "/dev/null",
                    "-o", tmp / "common.host.o"], check=True)
    for t in targets[1:]:
        inputs = {f: tmp / f"{f}.{t}.bc" for f in objects}
        groups = partition({f: inventory(run, bc, out / f"{f}.{t}.stamp") for f, bc in inputs.items()})
        print(f"==> Device kernels ({t}):", " ".join(f"{f}={len(g)}" for f, g in groups.items()), flush=True)
        for family in families:
            sources = inputs.values() if family == "common" else [inputs[family]]
            select(run, groups[family], sources, tmp / f"{family}.{t}.selected.bc")

    for family in families:
        obj = tmp / f"{family}_tu.o"
        run(bundler, "-type=o", "-targets=" + ",".join(targets), f"-input={tmp}/{family}.host.o",
            *(f"-input={tmp}/{family}.{t}.selected.bc" for t in targets[1:]), f"-output={obj}")
        dest = out / obj.name
        if dest.is_symlink() or not dest.exists() or digest(dest) != digest(obj):
            obj.replace(dest)


def main():
    compiler, out, *paths = map(Path, sys.argv[1:])
    objects = {p.name.removesuffix("_tu.o"): p for p in paths}
    if len(objects) != len(paths) or "common" in objects or not objects:
        raise ValueError("expected unique family objects")
    out.mkdir(exist_ok=True)
    outputs = [out / f"{f}_tu.o" for f in ("common", *objects)]
    # build.sh holds the object lock. Publish the cache stamp last and verify
    # both sides on reuse, including the order of inputs for ODR resolution.
    stamp = out / "partition.stamp"
    key = [digest(Path(__file__)), str(compiler), *(f"{p.name} {digest(p)}" for p in paths)]
    def state():
        return "\n".join([*key, *map(digest, outputs)])
    if (reuse_enabled() and stamp.is_file() and all(p.is_file() and not p.is_symlink() for p in outputs)
            and stamp.read_text() == state()):
        print("==> Reusing cached device partitions")
        return
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        prepare(compiler, objects, out, Path(tmp), ("common", *objects))
    stamp.write_text(state())


if __name__ == "__main__":
    main()
