#!/usr/bin/env python3
"""Wave-23F Track A. Sector-framed O_DIRECT Tier-2 reads. CPU execution and SYCL syntax only."""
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
    fast_ok = fast.is_dir() and os.access(fast, os.W_OK | os.X_OK)
    scratch = fast if fast_ok else Path("/tmp")
    env = {k: v for k, v in os.environ.items() if k != "B70_DSV41_TIER2_DIRECT"}
    with tempfile.TemporaryDirectory(prefix="dsv41-w23f-") as build, \
            tempfile.TemporaryDirectory(prefix="dsv41-w23f-shards-", dir=scratch) as work, \
            tempfile.TemporaryDirectory(prefix="dsv41-w23f-direct-", dir="/tmp") as real_tmp, \
            tempfile.TemporaryDirectory(prefix="dsv41-w23f-direct-", dir=scratch) as real_fast:
        exe = Path(build) / "w23f"
        env.update(TMPDIR=build, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1")
        wraps = ["_Znwm", "_Znam", "_ZnwmSt11align_val_t", "_ZnamSt11align_val_t",
                 "malloc", "calloc", "realloc", "posix_memalign", "posix_fadvise", "open"]
        real_dirs = [real_tmp] + ([real_fast] if fast_ok else [])
        print(f"Shard directory {scratch}; real O_DIRECT directories {' '.join(real_dirs)}", flush=True)
        for name, options in (
            ("g++ -O2", ["-O2"]),
            ("g++ ASan+UBSan", ["-O1", "-g", "-fsanitize=address,undefined",
                                "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-no-pie"]),
        ):
            print(name, flush=True)
            subprocess.run(["g++", *flags, *options, source, *(f"-Wl,--wrap={sym}" for sym in wraps),
                            "-o", exe], env=env, cwd=build, check=True)
            subprocess.run([exe, *real_dirs], env=env, cwd=work, check=True, timeout=120)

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
