"""Offline G31 check for the three Muse Wave 2AM Q3_K DPAS images.

Use a muse_tu.cpp capture made by check_xe_lpg_g31_isolation.py and the
matching Windows G31 object. The object is only used in an icx dry run to
get the compiler's SPIR-V settings. No device, model or installed DLL changes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

TARGET = "bmg_g31"
SYMBOL = re.compile(r"_ZTSN3b704muse7k23fast3dev10DpasKernelILj11ELi(\d+)ELi(\d+)EEE")
EXPECTED = {(8, 1), (16, 1), (32, 2)}


def driver_options(obj, work):
    # Use the exact extension list from this driver. Enabling *all* translator
    # extensions can add SPV_KHR_float_controls2, which these IGCs reject.
    cmd = ["icx", "-###", "/nologo", obj, "-fsycl", "-fsycl-targets=intel_gpu_" + TARGET,
           "/fp:precise", "/clang:-ffp-contract=off", "-Wno-overriding-option",
           "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", "-fsycl-device-code-split=per_kernel",
           "-fsycl-max-parallel-link-jobs=4", "clang_rt.builtins-x86_64.lib", "/Fe:dryrun.exe"]
    steps = subprocess.check_output(cmd, cwd=work, stderr=subprocess.STDOUT, text=True)
    (work / "driver.log").write_text(steps, encoding="utf8")

    def find(tool):
        candidates = [line for line in steps.splitlines() if tool in line]
        if len(candidates) != 1:
            raise ValueError("Review driver.log for " + tool)
        return re.findall(r'"([^"]+)"', candidates[0])

    split = find("sycl-post-link")
    flags = split[split.index("-split=kernel"):split.index("-o")]
    options = [s for s in find("--out-ext=spv") if s.startswith("-spirv-")]
    if "-symbols" not in flags or not any(s.startswith("-spirv-ext=-all") for s in options):
        raise ValueError("Unexpected compiler stages. Review driver.log")
    return flags, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("object", type=Path, help="Path to muse_tu.cpp.obj in the same G31 build")
    parser.add_argument("output", type=Path, help="A new directory outside the build")
    parser.add_argument("--ocloc", type=Path, required=True, help="Explicit path to the offline compiler")
    args = parser.parse_args()
    capture = args.capture.resolve(strict=True)
    flags = (capture / "flags.txt").read_text(encoding="utf8")
    if "intel_gpu_" + TARGET not in flags or "B70_XE_LPG" in flags or not flags.strip().endswith("muse_tu.cpp"):
        parser.error("Expected a G31 muse_tu.cpp capture")
    obj = args.object.resolve(strict=True)
    if obj.name != "muse_tu.cpp.obj":
        parser.error("Expected the Windows Muse object")
    compiler = args.ocloc.resolve(strict=True)
    work = args.output.resolve()
    work.mkdir(parents=True)
    split, options = driver_options(obj, work)
    with (work / "split.log").open("xb") as log:
        subprocess.run(["sycl-post-link", *split, "-o", "split.files", capture / "device.bc"],
                       cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)
    records = []
    variants = set()
    for line in (work / "split.files").read_text().splitlines()[1:]:
        bc, _, sym = line.split("|")
        symbol = (work / sym).read_text().strip()
        match = SYMBOL.fullmatch(symbol)
        if not match:
            continue
        variants.add(tuple(map(int, match.groups())))
        spv = work / (bc + ".spv")
        subprocess.run(["llvm-spirv", *options, bc, "-o", spv], cwd=work, check=True)
        binary = work / (bc + ".out")
        with (work / (bc + ".log")).open("xb") as log:
            run = subprocess.run([compiler, "-output", binary, "-file", spv, "-output_no_suffix",
                                  "-spirv_input", "-device", TARGET, "-options",
                                  "-ze-fp32-correctly-rounded-divide-sqrt"],
                                 cwd=work, stdout=log, stderr=subprocess.STDOUT)
        ok = run.returncode == 0 and binary.is_file() and binary.stat().st_size > 0
        records.append(dict(symbol=symbol, sha256=hashlib.sha256(spv.read_bytes()).hexdigest(),
                            exit_code=run.returncode, passed=ok))
        print("PASS" if ok else "FAIL", symbol, records[-1]["sha256"], flush=True)
    (work / "images.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf8")
    if variants != EXPECTED or len(records) != len(EXPECTED) or not all(r["passed"] for r in records):
        raise SystemExit("Missing or failed Q3_K images. Inspect the compiler logs")


if __name__ == "__main__":
    main()
