#!/usr/bin/env python3
"""
Track N3 Task 1: Official IKC CLI Spill Audit on Wave M gfx1200 Flash-GQA + Split-K HSACO.
Imports HIP_SRC and ComgrCompiler directly from Wave M's bench_flash_gqa.py,
compiles the 8-kernel gfx1200 HSACO into a temporary directory outside the repo,
and runs the official `python -B ikc/ikc.pyz scan <hsaco> --profile amd-rocm --json`.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(r"C:\Users\Steve\code\b70-optimization-lab")
WAVE_M_DIR = REPO / "experiments" / "hybrid-wave-m-gqa-and-w5"
IKC_PYZ = REPO / "ikc" / "ikc.pyz"
OUT_JSON = Path(__file__).with_name("ikc_scan_flash_gqa_results.json")

sys.path.insert(0, str(WAVE_M_DIR))
import bench_flash_gqa as wm  # noqa: E402


def main():
    scratch = Path(tempfile.mkdtemp(prefix="n3_ikc_scan_"))
    try:
        compiler = wm.ComgrCompiler()
        hsaco, comgr_meta = compiler.compile_hip(wm.HIP_SRC)
        hsaco_path = scratch / "flash_gqa_gfx1200.hsaco"
        hsaco_path.write_bytes(hsaco)

        cmd = [
            sys.executable, "-B", str(IKC_PYZ),
            "scan", str(hsaco_path),
            "--profile", "amd-rocm",
            "--json",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=str(REPO))
        print(f"ikc.pyz returncode={r.returncode}")
        if r.stderr.strip():
            print("STDERR:", r.stderr.strip())
        scan_obj = json.loads(r.stdout)

        # Scrub temp hsaco path from stored JSON (zero host path leakage)
        def scrub(obj):
            if isinstance(obj, dict):
                return {k: scrub(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [scrub(x) for x in obj]
            if isinstance(obj, str):
                obj = obj.replace(str(hsaco_path), "<temp>/flash_gqa_gfx1200.hsaco")
                obj = obj.replace(str(hsaco_path).replace("\\", "/"), "<temp>/flash_gqa_gfx1200.hsaco")
                obj = obj.replace(str(scratch), "<temp>")
                obj = obj.replace(str(scratch).replace("\\", "/"), "<temp>")
                return obj
            return obj

        out = {
            "comgr_version": compiler.version,
            "isa": "amdgcn-amd-amdhsa--gfx1200",
            "compile_opts": ["-O3", "-ffp-contract=off"],
            "hsaco_bytes": len(hsaco),
            "ikc_cli_cmd": "python -B ikc/ikc.pyz scan <temp>/flash_gqa_gfx1200.hsaco --profile amd-rocm --json",
            "ikc_cli_returncode": r.returncode,
            "comgr_meta": comgr_meta,
            "ikc_scan_report": scrub(scan_obj),
        }
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out["ikc_scan_report"], indent=2))
        print(f"WROTE {OUT_JSON}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
