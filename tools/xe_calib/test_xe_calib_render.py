#!/usr/bin/env python3
"""Pure-Python unit tests for render_hardware_md.py (no GPU or compiler needed)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import render_hardware_md  # noqa: E402

REFERENCE_JSON = (
    REPO_ROOT
    / "data"
    / "inference-results"
    / "hardware"
    / "intel-b70-230w-20261227"
    / "b70_hw_calib.json"
)


def make_b50_fixture() -> dict:
    """Synthetic 16 GiB B50 (bmg_g21, xe-calib.v1) fixture with budget-clamped working sets."""
    def st(med: float, spread: float = 2.0, n: int = 10) -> dict:
        return {
            "n": n,
            "min": round(med - spread, 2),
            "p10": round(med - spread * 0.5, 2),
            "median": med,
            "mean": med,
            "p90": round(med + spread * 0.5, 2),
            "max": round(med + spread, 2),
        }

    vram = []
    for op, val in (
        ("ro_default", 450.12), ("ro_streaming", 445.0), ("wo_streaming", 310.45),
        ("wo_default", 612.3), ("copy_default", 398.2), ("copy_streaming", 300.1),
        ("triad_streaming", 280.0), ("sycl_memcpy_d2d", 415.6),
    ):
        vram.append({
            "op": op, "size_mib": 128, "byte_mult": 2 if "copy" in op or "memcpy" in op else 1,
            "gbps_stats": st(val), "gpu_ms_stats": st(0.6, 0.02), "host_ms_stats": st(0.65, 0.02),
            "raw_gbps": [val],
        })
    cache = []
    for ws in (4096, 4194304, 16777216, 67108864):
        cache.append({"mode": "ro", "ws_bytes": ws, "grid": 4096, "iters": 128,
                      "gbps_stats": st(5200.5), "raw_gbps": [5200.5]})
        cache.append({"mode": "rw", "ws_bytes": ws, "grid": 4096, "iters": 128,
                      "gbps_stats": st(7800.25), "raw_gbps": [7800.25]})

    return {
        "schema": "xe-calib.v1",
        "tool_version": "xe_calib 1.0.0",
        "pci_bdf": "0000:43:00.0",
        "quick": False,
        "max_vram_mib": 4096,  # exactly 25% of 16 GiB
        "max_pcie_mib": 64,    # low-MemAvailable host rule (3 * 64 MiB host buffers)
        "aot_target": "bmg_g21",
        "memory_plan": {
            "gmem_quarter_mib": 4096, "max_vram_mib_requested": 0, "max_pcie_mib_requested": 0,
            "shared_buffer_mib": 512, "total_device_alloc_bytes": 1900000000, "sysfs_bdf_exists": True,
        },
        "device": {
            "name": "Intel(R) Arc(TM) Pro B50 Graphics",
            "driver_version": "1.18.40734+11",
            "max_compute_units": 80,
            "global_mem_bytes": 16 * 1024 * 1024 * 1024,
            "local_mem_bytes": 131072,
            "max_work_group_size": 1024,
            "max_clock_mhz": 2600,
        },
        "vram_bw": vram,
        "cache_sweep": cache,
        "slm_bw": [
            {"mode": "read", "tbps_stats": st(10.5, 0.2), "raw_tbps": [10.5]},
            {"mode": "write", "tbps_stats": st(5.2, 0.1), "raw_tbps": [5.2]},
        ],
        "launch_sync": {
            "single_submit_wait_us": st(28.31, 3.0),
            "single_submit_wait_raw_us": [28.31],
            "event_wait_us": st(5.1, 0.5),
            "barrier_submit_wait_us": st(25.4, 2.0),
            "bursts": [{"n": n, "submit_us_per_k": st(21.2), "wall_us_per_k": st(21.5),
                        "gpu_kernel_dur_us": st(0.6), "gpu_inter_kernel_gap_us": st(20.1)}
                       for n in (1, 10, 50, 200, 500)],
        },
        "pcie_transfer": [
            {"mem": "pinned", "dir": "h2d", "bytes": 64 * 1024 * 1024,
             "gbps_stats": st(26.8, 0.5), "host_us_stats": st(2500.0, 40), "raw_gbps": [26.8]},
            {"mem": "pinned", "dir": "d2h", "bytes": 64 * 1024 * 1024,
             "gbps_stats": st(26.4, 0.5), "host_us_stats": st(2530.0, 40), "raw_gbps": [26.4]},
            {"mem": "pageable", "dir": "h2d", "bytes": 64 * 1024 * 1024,
             "gbps_stats": st(20.1, 0.4), "host_us_stats": st(3300.0, 50), "raw_gbps": [20.1]},
            {"mem": "pageable", "dir": "d2h", "bytes": 64 * 1024 * 1024,
             "gbps_stats": st(10.9, 0.4), "host_us_stats": st(6100.0, 80), "raw_gbps": [10.9]},
            {"mem": "pinned", "dir": "bidir", "bytes": 64 * 1024 * 1024,
             "gbps_stats": st(27.9, 0.4), "host_us_stats": st(4800.0, 50), "raw_gbps": [27.9]},
        ],
        "compute_peaks": [
            {"name": "bf16_xmx_dpas", "unit": "TF/s", "grid": 16384, "iters": 4096,
             "stats": st(120.5), "raw": [120.5]},
            {"name": "fp16_xmx_dpas", "unit": "TF/s", "grid": 16384, "iters": 4096,
             "stats": st(120.5), "raw": [120.5]},
            {"name": "int8_xmx_dpas", "unit": "TOP/s", "grid": 16384, "iters": 4096,
             "stats": st(241.0), "raw": [241.0]},
        ],
        "gemm_bf16_xmx": [
            {"shape": "4096x4096", "M": 512, "N": 4096, "K": 4096, "tfs_stats": st(55.2),
             "ms_stats": st(0.31, 0.01), "eff_gbps_median": 250.0, "raw_ms": [0.31]},
        ],
        "gemv_m1": [
            {"dtype": "bf16", "shape": "4096x4096", "N": 4096, "K": 4096, "gbps_stats": st(390.4),
             "us_stats": st(430.0), "raw_us": [430.0]},
        ],
    }


class RenderHardwareMdTest(unittest.TestCase):
    def test_reference_b70_fields(self) -> None:
        self.assertTrue(REFERENCE_JSON.is_file(), f"Missing read-only reference JSON: {REFERENCE_JSON}")
        data = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "b70-hw-calibration.v1")
        md = render_hardware_md.render(data)
        for needle in ("596.90", "435.21", "183.42", "366.84", "24.48", "28.66", "FlatCCS", "wo_default"):
            self.assertIn(needle, md, f"Expected {needle!r} in rendered reference report")

        # CLI path produces identical Markdown and accepts --title.
        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "b70_hw.md"
            subprocess.run(
                [sys.executable, "-B", str(HERE / "render_hardware_md.py"),
                 "--input", str(REFERENCE_JSON), "--output", str(out_md),
                 "--title", "B70 Reference Calibration"],
                check=True, capture_output=True, text=True,
            )
            rendered = out_md.read_text(encoding="utf-8")
            self.assertTrue(rendered.startswith("# B70 Reference Calibration\n"))
            self.assertIn("596.90", rendered)

    def test_synthetic_16gib_b50_xe_calib_v1(self) -> None:
        data = make_b50_fixture()
        md = render_hardware_md.render(data, "B50 16 GiB Synthetic")
        for needle in (
            "# B50 16 GiB Synthetic", "B50", "bmg_g21", "xe-calib.v1", "0000:43:00.0",
            "16.00 GiB", "4096", "64", "450.12", "310.45", "FlatCCS", "wo_default",
            "26.800", "5.200", "120.50",
        ):
            self.assertIn(needle, md, f"Expected {needle!r} in rendered B50 fixture report")
        self.assertEqual(data["max_vram_mib"] * 4 * 1024 * 1024, data["device"]["global_mem_bytes"])

        with tempfile.TemporaryDirectory() as td:
            in_json = Path(td) / "b50.json"
            out_md = Path(td) / "sub" / "b50.md"
            in_json.write_text(json.dumps(data), encoding="utf-8")
            subprocess.run(
                [sys.executable, "-B", str(HERE / "render_hardware_md.py"),
                 "--input", str(in_json), "--output", str(out_md)],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("B50", out_md.read_text(encoding="utf-8"))

    def test_partial_sections_render_cleanly(self) -> None:
        partial = {
            "schema": "xe-calib.v1",
            "tool_version": "xe_calib 1.0.0",
            "pci_bdf": "0000:03:00.0",
            "quick": True,
            "max_vram_mib": 3072,
            "max_pcie_mib": 64,
            "aot_target": "bmg_g31",
            "device": {"name": "Intel(R) Arc(TM) Pro B70 Graphics", "global_mem_bytes": 34242297856,
                       "local_mem_bytes": 65536},
            "vram_bw": [],
            "cache_sweep": [],
            "slm_bw": [],
            "launch_sync": {},
            "pcie_transfer": [],
            "compute_peaks": [],
            "gemm_bf16_xmx": [],
            "gemv_m1": [],
        }
        md = render_hardware_md.render(partial)
        self.assertIn("_Not measured (vram section not selected)._", md)
        self.assertIn("_Launch/sync section not measured._", md)
        self.assertIn("FlatCCS", md)
        with self.assertRaises(ValueError):
            render_hardware_md.render({"schema": "unknown.v9"})

    def test_empty_stats_render_unavailable(self) -> None:
        data = make_b50_fixture()
        for row in data["vram_bw"]:
            row["gbps_stats"] = {"n": 0, "min": 0, "p10": 0, "median": 0, "mean": 0, "p90": 0, "max": 0}
        data["slm_bw"][0]["tbps_stats"]["n"] = 0
        md = render_hardware_md.render(data)
        self.assertIn("unavailable", md)
        ro_line = next(ln for ln in md.splitlines() if ln.startswith("| `ro_default` |"))
        self.assertIn("unavailable", ro_line)
        self.assertNotIn("0.00", ro_line)
        slm_line = next(ln for ln in md.splitlines() if ln.startswith("| `read` |"))
        self.assertIn("unavailable", slm_line)

    def test_bool_rejection_and_null_budgets(self) -> None:
        self.assertEqual(render_hardware_md.fnum(True), "-")
        self.assertEqual(render_hardware_md.fnum(False, 3), "-")
        self.assertEqual(render_hardware_md.human_bytes(True), "-")
        self.assertEqual(render_hardware_md.prefer_largest([{"size_mib": True}, {"size_mib": 128}], "size_mib"), 128)
        data = make_b50_fixture()
        data["max_vram_mib"] = None
        data["max_pcie_mib"] = None
        data["device"]["global_mem_bytes"] = True
        data["vram_bw"].append({"op": "ro_default", "size_mib": True, "gbps_stats": {"n": 1, "median": 99999.0}})
        md = render_hardware_md.render(data)
        self.assertNotIn("None MiB", md)
        budget_line = next(ln for ln in md.splitlines() if "Working-set budget" in ln)
        self.assertTrue(budget_line.endswith("| - |"), budget_line)
        gmem_line = next(ln for ln in md.splitlines() if ln.startswith("| Global memory |"))
        self.assertIn("| - |", gmem_line)
        # bool size_mib=True must not be treated as 1 MiB or selected as max.
        self.assertIn("(`128 MiB` working set)", md)

    def test_mixed_compute_units_per_row(self) -> None:
        data = make_b50_fixture()
        md = render_hardware_md.render(data)
        bf16_line = next(ln for ln in md.splitlines() if ln.startswith("| `bf16_xmx_dpas` |"))
        int8_line = next(ln for ln in md.splitlines() if ln.startswith("| `int8_xmx_dpas` |"))
        self.assertIn("`TF/s`", bf16_line)
        self.assertNotIn("TOP/s", bf16_line)
        self.assertIn("`TOP/s`", int8_line)
        self.assertNotIn("TF/s", int8_line)
        self.assertNotIn("All peak rates reported by the tool in `TOP/s`", md)

    def test_512_mib_max_selection_and_other_edges(self) -> None:
        base = make_b50_fixture()
        vram_512 = json.loads(json.dumps(base["vram_bw"]))
        for r in vram_512:
            r["size_mib"] = 512
            if r["op"] == "ro_default":
                r["gbps_stats"]["median"] = 501.25
        vram_256 = json.loads(json.dumps(vram_512))
        for r in vram_256:
            r["size_mib"] = 256
        data = dict(base)
        data["vram_bw"] = base["vram_bw"] + vram_256 + vram_512
        md = render_hardware_md.render(data)
        self.assertIn("(`512 MiB` working set)", md)
        self.assertIn("| Operation (`512 MiB` working set) |", md)
        self.assertIn("Cross-check at `256 MiB`", md)
        self.assertIn("501.25", md)

        # With 1024 MiB present, 512 MiB must not be hardcoded as max either.
        vram_1024 = json.loads(json.dumps(vram_512))
        for r in vram_1024:
            r["size_mib"] = 1024
        data["vram_bw"] = data["vram_bw"] + vram_1024
        md2 = render_hardware_md.render(data)
        self.assertIn("(`1024 MiB` working set)", md2)

        # Bidirectional summary must still be reported when its size != pref_bytes.
        data_bidir = make_b50_fixture()
        for r in data_bidir["pcie_transfer"]:
            if r["dir"] == "bidir":
                r["bytes"] = 32 * 1024 * 1024
        md_bidir = render_hardware_md.render(data_bidir)
        self.assertIn("bidirectional aggregate", md_bidir)
        self.assertIn("`32 MiB`", md_bidir)

        # Launch/sync with only event_wait_us and barrier_submit_wait_us still renders.
        data_ls = make_b50_fixture()
        data_ls["launch_sync"] = {
            "event_wait_us": {"n": 5, "min": 3.0, "p90": 6.0, "median": 4.5, "max": 7.0},
            "barrier_submit_wait_us": {"n": 5, "min": 20.0, "p90": 30.0, "median": 25.0, "max": 35.0},
        }
        md_ls = render_hardware_md.render(data_ls)
        self.assertNotIn("_Launch/sync section not measured._", md_ls)
        self.assertIn("4.50", md_ls)
        self.assertIn("25.00", md_ls)


if __name__ == "__main__":
    unittest.main()
