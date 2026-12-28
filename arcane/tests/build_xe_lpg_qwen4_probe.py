"""Build an experimental Windows Qwen4-35B probe alongside an existing Xe-LPG build.

In an Intel oneAPI / Visual Studio x64 shell run

    python arcane/tests/build_xe_lpg_qwen4_probe.py --build-dir arcane/build/windows-xe-lpg --output-dir <scratch>

Only a private copy of the pinned graph is patched. No driver or GPU is needed to
build. Run check_xe_lpg_images.py --qwen4-probe on the resulting q4probe.exe
before hardware testing. The command accepts the main GGUF, a generation budget
(0 means load-only), then one or more prompts as raw strings or ids:12,34,56.
"""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BASE = "99830c85fe2199126981c1aa1f34e9424403864f3883f892c94ef0618df05476"
GRAPH = "qwen4_xe1_probe.hpp"


def prepare(root, scratch, staging_study=False):
    raw = (root / "src/models/qwen4_graph.hpp").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != BASE:
        raise SystemExit("The Qwen4 graph changed. Review and revalidate this experiment against the new source.")
    (scratch / GRAPH).write_bytes(raw)
    patches = ["qwen4_xe1_probe.patch"]
    if staging_study:
        patches.append("qwen4_xe1_staging.patch")
    for name in patches:
        patch = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        subprocess.run(["git", "apply", "--no-index", "--whitespace=error-all", "--include=" + GRAPH, "-"],
                       input=patch, cwd=scratch, check=True)
    generated = (scratch / GRAPH).read_bytes()
    if b"xe_lpg_qwen4::launch_ffn" not in generated or b"probeMemory" not in generated:
        raise SystemExit("Probe patch did not apply")
    if (b"B70_XE_LPG_QWEN4_PIPELINE" in generated) != staging_study:
        raise SystemExit("Unexpected staging configuration")
    print("Generated", GRAPH, hashlib.sha256(generated).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arcane", type=Path, default=HERE.parent)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", help="Check the source pin and patch only")
    parser.add_argument("--staging-study", action="store_true",
                        help="Allow chunk-size and double-buffer experiments in the private probe")
    args = parser.parse_args()
    root = args.arcane.resolve(strict=True)
    build = (args.build_dir or root / "build/windows-xe-lpg").resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen4-xe1-") as folder:
        scratch = Path(folder)
        prepare(root, scratch, args.staging_study)
        if args.prepare_only:
            shutil.copyfile(scratch / GRAPH, output / GRAPH)
            return
        cache = (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
        if ("B70_AOT_TARGET:STRING=spir64" not in cache or
                not any(line.lower() in ("b70_xe_lpg:bool=on", "b70_xe_lpg:bool=true", "b70_xe_lpg:bool=1")
                        for line in cache) or not (build / "win32/unistd.h").is_file()):
            raise SystemExit("Select an existing Xe-LPG build produced with build_windows.ps1 -XeLpg")
        inc = root / "include"
        dirs = [scratch, root / "src/models", root / "src", inc, inc / "runtime", inc / "loaders", build / "win32"]
        dirs += [inc / "kernels" / x for x in ("dpas", "moe", "attention", "ssm", "norm_hc", "quant", "sampling")]
        flags = [
            "icx", "-DB70_XE_LPG=1", "-DB70_QWEN4_XE1_PROBE=1", "-DNOMINMAX", "-DWIN32_LEAN_AND_MEAN",
            "-D_CRT_NONSTDC_NO_WARNINGS", "-D_CRT_SECURE_NO_WARNINGS", "/DWIN32", "/D_WINDOWS", "/EHsc",
            "/O2", "/Ob2", "/DNDEBUG", "-Qstd:c++20", "-MD", "/bigobj", "/utf-8", "/W1",
            "-Wno-deprecated-declarations", "-fsycl", "-fsycl-targets=spir64", "/fp:precise",
            "/clang:-ffp-contract=off", "-Wno-overriding-option", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
        ]
        subprocess.run([*flags, *("-I" + str(d) for d in dirs), "/c", str(HERE / "test_xe_lpg_qwen4_probe.cpp"),
                        "/Foq4probe.obj"], cwd=scratch, check=True)
        subprocess.run([*flags, "-fsycl-device-code-split=per_kernel", "-fsycl-max-parallel-link-jobs=4",
                        "q4probe.obj", "clang_rt.builtins-x86_64.lib", "/Fe:q4probe.exe"], cwd=scratch, check=True)
        shutil.copyfile(scratch / "q4probe.exe", output / "q4probe.exe")
        print(output / "q4probe.exe", hashlib.sha256((output / "q4probe.exe").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
