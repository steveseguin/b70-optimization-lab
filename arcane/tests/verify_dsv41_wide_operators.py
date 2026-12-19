#!/usr/bin/env python3
"""Compile and verify DeepSeek 1214 Lossless prompt operators for 513..1024 rows.

Use --build first. Run --verify on an idle host with the Arcane runtime environment.
K-quant, Engram, MLA and expert references share the candidate's AOT image.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

from arcane_include import include_flags
from arcane_zeinfo import added_spills, scan
from arcane_probe import check_health, check_idle, journal_cursor
from test_dsv41_w22w_stage3_formats_gpu import bf16_region

TESTS = Path(__file__).resolve().parent
MODELS = TESTS.parent / "src/models"
CASES = {
    "dense": ("w21z_lossless_kquant_prefill", 4, ["--gpu"]),
    "engram": ("w22b_engram_q6k_prefill", 5, ["--gpu"]),
    "attention": ("w22i_lossless_mla_v3", 4, ["--wide"]),
    "experts": ("w22w_stage3_formats", 5, []),
    "exchange": ("w23g_epn_p2p_fast", 4, []),
}


def audit(path):
    # The pre-existing V2 attention oracle has a spill on IGC 2.43.9.
    # Check names and byte counts against the measured pre-change image.
    # Compare the large expert test with an isolated build of its previous version.
    # Linking the unified engine changes register allocation on three existing kernels.
    name = ("2026-12-19-dsv41-wide-expert-reference.json" if path.name == "experts"
            else "2026-12-19-arcane-compiler-baseline.json")
    baseline = TESTS.parents[1] / "data" / name
    reference = json.loads(baseline.read_text())
    image = scan(path)
    changed = added_spills(image, reference)
    if changed:
        raise ValueError(f"New or changed register spills in {path}: {changed}")
    return dict(**image, baseline_sha256=reference["sha256"], new_or_changed=changed)


def build(name, folder):
    compiler = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
    source = TESTS / f"test_dsv41_{CASES[name][0]}_gpu.cpp"
    cmd = [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-null-character",
           "-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", "-foffload-fp32-prec-div",
           "-foffload-fp32-prec-sqrt", "-fsycl-targets=intel_gpu_bmg_g31", "-fsycl-device-code-split=per_source",
           "-fsycl-max-parallel-link-jobs=1", "-DB70_DSV41_WIDE_TEST=1", *include_flags(), f"-I{MODELS}"]
    if name == "experts":
        region = folder / "bf16.inc"
        region.write_text(bf16_region((MODELS / "deepseek41_graph.hpp").read_text()))
        cmd += ["-DTEST_GPU_MODE=1", f'-DW22W_BF16_REGION="{region}"']
    with (folder / f"{name}.build.log").open("w") as log:
        subprocess.run([*cmd, source, "-o", folder / name], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1500)
    return audit(folder / name)


def results(name, text):
    if name in ("dense", "engram"):
        families = 10 if name == "dense" else 1
        rows = re.findall(r"^PARITY family=(\w+) path=\w+ M=(513|641|1023|1024) pattern=([0-3]) "
                          r"memcmp=0 max_ulp_diff=0$", text, re.M)
        gold = re.findall(r"^ORACLE family=(\w+) pattern=([0-3]) tokens=1024 shipped_m1_memcmp=0$", text, re.M)
        if (len(set(rows)) != families * 16 or len(set(gold)) != families * 4
                or {r[0] for r in rows} != {r[0] for r in gold}
                or not re.search(r"GPU 0-ULP parity_cases=\d+ floats=\d+ failures=0", text)):
            raise ValueError("Missing M=1, independent reference or wide prefill cases")
        return dict(reference_cases=len(gold), wide_cases=len(rows), families=sorted({r[0] for r in rows}))
    if name == "attention":
        m = re.search(r"^PARITY cases=64 exact=64 out_vals=(\d+) memcmp=0 ALL_PASS$", text, re.M)
        if not m:
            raise ValueError("Incomplete attention, output and ring comparisons")
        return dict(wide_cases=64, output_floats=int(m[1]), ring_halfs=64 * 128 * 512)
    if name == "experts":
        hits = re.findall(r"^WIDE_MOE (\S+) M=(\d+) hits=(\d+) floats=(\d+) memcmp=0$", text, re.M)
        if (len(hits) != 9 or len({r[0] for r in hits}) != 3 or len(set(hits)) != 9 or "ALL PASS" not in text
                or any(int(n) != {513: 1539, 1023: 3069, 1024: 6144}[int(m)] or int(f) != 5120 * int(n)
                       for _, m, n, f in hits)):
            raise ValueError("Missing mixed or all-MXFP4 bank comparisons")
        return dict(wide_cases=len(hits), output_floats=sum(int(r[3]) for r in hits), banks=sorted({r[0] for r in hits}))
    if ("HIT_BOUND M=513,1023,1024,1365,1366 hits=3078,6138,6144,8190,8196 mismatches=0" not in text
            or "WIDE_STAGED n=4 M=513,1023,1024 patterns=2 mismatches=0" not in text
            or not re.search(r"^W23G_EPN checks=\d+ failures=0$", text, re.M)
            or not re.search(r"^GPU exchanges=3094 memcmp_cpu=3094 memcmp_fast_slow=1547 .* mismatches=0$", text, re.M)):
        raise ValueError("Missing direct, staged or CPU exchange comparisons")
    # Each pair uses the same transport. Six wide cases disable P2P on
    # both implementations and exercise four logical ranks on one device.
    return dict(exchanges=3094, fast_vs_slow=1547, cpu_checks=3094, wide_forced_staging=6)


def verify(name, folder, cursor):
    check_idle()
    check_health(cursor)
    binary = folder / name
    image = audit(binary)
    _, card, args = CASES[name]
    env = {k: v for k, v in os.environ.items() if not k.startswith("B70_")}
    env.update(ZE_AFFINITY_MASK=str(card), ONEAPI_DEVICE_SELECTOR="level_zero:0",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", B70_PROF="0")
    path = folder / f"{name}.log"
    with path.open("x") as log:
        p = subprocess.Popen([binary, *args], env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 1200
        try:
            while p.poll() is None:
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    check_health(cursor)
                    if time.monotonic() >= deadline:
                        raise TimeoutError(path)
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                p.wait(timeout=60)
    check_health(cursor)
    check_idle()
    if p.returncode:
        raise RuntimeError(f"Operator test failed with {p.returncode} in {path}")
    return image | results(name, path.read_text()) | dict(card=card, new_gpu_faults=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=tuple(CASES))
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    start = journal_cursor() if args.verify else None
    for name in ([args.case] if args.case else CASES):
        print(time.strftime("%H:%M:%S"), name, flush=True)
        summary = build(name, target) if args.build else verify(name, target, start)
        print(name, summary, flush=True)
        if args.verify:
            (target / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
