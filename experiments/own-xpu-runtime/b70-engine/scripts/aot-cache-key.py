#!/usr/bin/env python3
"""Fingerprint inputs to the optional Arcane AOT object cache."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def hash_file(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def declared_backend_files():
    # ocloc can dlopen IGC, and compiler wrappers can invoke helpers that
    # neither their --version nor the C++ depfile identifies.
    manifest_name = os.environ.get("B70_AOT_TOOLCHAIN_MANIFEST")
    if not manifest_name:
        raise ValueError("no AOT toolchain manifest")
    manifest = Path(manifest_name)
    if not manifest.is_absolute() or not manifest.is_file():
        raise ValueError("expected absolute path to an AOT toolchain manifest")
    files = {}
    for name in manifest.read_text(encoding="utf-8").splitlines():
        if not name.strip() or name.lstrip().startswith("#"):
            continue
        path = Path(name)
        if not path.is_absolute():
            raise ValueError("expected absolute backend path")
        real = path.resolve(strict=True)
        if not real.is_file():
            raise ValueError("backend entry is not a regular file")
        files[name] = [str(real), hash_file(real)]
    if not files:
        raise ValueError("empty AOT toolchain manifest")
    return files


def toolchain_key(compiler):
    backends = declared_backend_files()
    identity = {}
    for name, candidate in (("icpx", compiler), ("ocloc", shutil.which("ocloc"))):
        if candidate:
            real = Path(candidate).resolve(strict=True)
            identity[name] = [candidate, str(real), hash_file(real)]
    version = subprocess.check_output([compiler, "--version"], timeout=10).decode()
    if not version.strip():
        raise ValueError("empty compiler version")
    env_names = (
        "PATH", "CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "GCC_EXEC_PREFIX",
        "COMPILER_PATH", "LIBRARY_PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT", "ONEAPI_ROOT",
        "SYCL_ROOT", "SOURCE_DATE_EPOCH", "CXXFLAGS", "CPPFLAGS",
    )
    return fingerprint([identity, backends, version, {k: os.environ.get(k) for k in env_names}])


def make_dependencies(raw):
    # Clang -M uses Make escaping (backslash for whitespace/# and $$ for $).
    line = raw.replace("\\\n", "").strip()
    prefix = "arcane-cache-deps:"
    if not line.startswith(prefix) or "\n" in line:
        raise ValueError("unexpected dependency rule")
    deps, token = [], []
    args = iter(line[len(prefix):])
    for char in args:
        if char.isspace():
            if token:
                deps.append("".join(token))
                token.clear()
        elif char == "\\":
            escaped = next(args, None)
            if escaped is None or escaped not in " \t#:\\":
                raise ValueError("unsupported dependency path escape")
            token.append(escaped)
        elif char == "$":
            if next(args, None) != "$":
                raise ValueError("unexpected Make substitution")
            token.append("$")
        elif char == "#":
            raise ValueError("unexpected dependency comment")
        else:
            token.append(char)
    if token:
        deps.append("".join(token))
    return sorted(set(deps))


def object_key(compiler, toolchain, source_arg, flags):
    # Include system headers too; failure or an ambiguous rule is a cache miss.
    raw = subprocess.check_output(
        [compiler, *flags, "-M", "-MT", "arcane-cache-deps", source_arg],
        timeout=60, stderr=subprocess.DEVNULL,
    ).decode()
    dependencies = {}
    for name in make_dependencies(raw):
        real = Path(name).resolve(strict=True)
        dependencies[name] = [str(real), hash_file(real)]
    if not any(path == str(Path(source_arg).resolve()) for path, _ in dependencies.values()):
        raise ValueError("dependency rule did not include its source")
    return fingerprint(["arcane-aot-v1", str(Path.cwd()), toolchain, source_arg, flags, dependencies])


if __name__ == "__main__":
    try:
        mode, compiler, *args = sys.argv[1:]
        if mode == "toolchain" and not args:
            print(toolchain_key(compiler))
        elif mode == "object" and len(args) >= 2:
            print(object_key(compiler, args[0], args[1], args[2:]))
        else:
            raise ValueError("invalid cache-key invocation")
    except (OSError, ValueError, subprocess.SubprocessError):
        # Unavailable or ambiguous dependency information is a cache miss.
        sys.exit(1)
