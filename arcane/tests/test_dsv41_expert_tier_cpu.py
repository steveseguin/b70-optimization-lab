#!/usr/bin/env python3
"""Wave-22T Track B. CPU execution and SYCL syntax only, with disposable GGUF shards."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    source = Path(__file__).resolve().with_suffix(".cpp")
    flags = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
             "-I", str(source.parents[1] / "include")]
    fast = Path("/mnt/fast-ai/tmp")
    scratch = fast if fast.is_dir() and os.access(fast, os.W_OK | os.X_OK) else Path("/tmp")
    with tempfile.TemporaryDirectory(prefix="dsv41-tier-") as build, \
            tempfile.TemporaryDirectory(prefix="dsv41-shards-", dir=scratch) as work:
        exe = Path(build) / "tier"
        env = dict(os.environ, TMPDIR=build, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1")
        wraps = ["_Znwm", "_Znam", "_ZnwmSt11align_val_t", "_ZnamSt11align_val_t",
                 "malloc", "calloc", "realloc", "posix_memalign", "posix_fadvise", "open"]
        print(f"Shard directory {scratch}", flush=True)
        for name, options in (
            ("g++ -O2", ["-O2"]),
            ("g++ ASan+UBSan", ["-O1", "-g", "-fsanitize=address,undefined",
                                "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-no-pie"]),
        ):
            print(name, flush=True)
            subprocess.run(["g++", *flags, "-DB70_SHARED_HOST_ONLY", "-DB70_TIER_TEST_WRAP",
                            *options, source, *(f"-Wl,--wrap={sym}" for sym in wraps), "-o", exe],
                           env=env, cwd=build, check=True)
            subprocess.run([exe], env=env, cwd=work, check=True, timeout=90)

        icpx = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
        if not Path(icpx).is_file():
            print("SKIPPED BMG-G31 and Xe-LPG syntax checks (icpx unavailable)")
            return
        for target, options in (
            ("BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
            ("Xe-LPG", ["-fsycl-targets=spir64", "-DB70_XE_LPG=1"]),
        ):
            subprocess.run([icpx, *flags, "-fsycl", "-fsyntax-only", *options, source],
                           env=env, cwd=build, check=True)
            print(f"PASS {target} icpx -fsycl -fsyntax-only -Werror", flush=True)


if __name__ == "__main__":
    main()
