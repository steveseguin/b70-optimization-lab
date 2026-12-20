#!/usr/bin/env python3
"""Wave-24M CPU, sanitizer, and optional SYCL syntax gate for Muse HostPrefixCache."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
ROOT = ARCANE.parent
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
FLAGS = ["-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-overriding-option",
         "-Wno-unused-command-line-argument", *include_flags(), f"-I{ARCANE / 'src/models'}"]


def run(cmd, env=None, timeout=300):
    proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(proc.stdout, end="", flush=True)
    proc.check_returncode()
    return proc.stdout


def main():
    with tempfile.TemporaryDirectory(prefix="w24m-hc-") as tmp:
        exe = Path(tmp) / "host_hc"
        run(["g++", *FLAGS, "-ffp-contract=off", SOURCE, "-o", exe])
        out = run([exe])
        if "HOST_W24M_HC_PASS" not in out:
            raise AssertionError("missing HOST_W24M_HC_PASS")
        san = Path(tmp) / "host_hc_san"
        run(["g++", *FLAGS, "-O1", "-ffp-contract=off",
             "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
             "-fno-omit-frame-pointer", "-no-pie", SOURCE, "-o", san])
        env = os.environ.copy()
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        if "HOST_W24M_HC_PASS" not in run([san], env=env):
            raise AssertionError("missing sanitized HOST_W24M_HC_PASS")
        print("W24M_ASAN_UBSAN_PASS", flush=True)

    # Check source-level invariants for twin-mirror restore and zero kernel delta.
    graph = (ARCANE / "src/models/muse_glimmer_graph.hpp").read_text()
    dflash = (ARCANE / "src/models/muse_glimmer_dflash.hpp").read_text()
    for needle in ("plan_swa_slice", "visit_layer_kv", "if (twin) q.memcpy(twin, src + off, bytes);",
                   "prefill_tokens(", "supports_host_prefill(", "set_serve_mode("):
        if needle not in graph:
            raise AssertionError(f"missing {needle!r} in muse_glimmer_graph.hpp")
    for needle in ("host_cache_bytes(", "save_host_cache(", "restore_host_cache(", "restore_history("):
        if needle not in dflash:
            raise AssertionError(f"missing {needle!r} in muse_glimmer_dflash.hpp")
    print("W24M_SOURCE_CONTRACTS_PASS", flush=True)

    if Path(ICPX).exists():
        setup = f"source {SETVARS} --force >/dev/null 2>&1 && " if SETVARS.exists() else ""
        for target, define in (("intel_gpu_bmg_g31", None), ("intel_gpu_mtl_u", "-DB70_XE_LPG=1")):
            extra = [define] if define else []
            run(["bash", "-c", setup + 'exec "$@"', "compile", ICPX, *FLAGS,
                 "-fsycl", f"-fsycl-targets={target}", *extra, "-Wno-error=unused-parameter",
                 "-fsyntax-only", ARCANE / "src/models/muse_tu.cpp"], timeout=1200)
            print(f"W24M_SYNTAX_PASS muse_tu {target}", flush=True)
    else:
        print("W24M_SYNTAX_SKIP icpx unavailable", flush=True)


if __name__ == "__main__":
    main()
