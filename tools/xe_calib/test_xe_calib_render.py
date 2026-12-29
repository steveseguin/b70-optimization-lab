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



class RenderProfilingSourceTest(unittest.TestCase):
    def st(self, med: float, n: int = 10) -> dict:
        return {"n": n, "min": med, "p10": med, "median": med, "mean": med, "p90": med, "max": med}

    def full_fixture(self, source: str | None = "device") -> dict:
        import copy
        data = copy.deepcopy(make_b50_fixture())
        data["input_fill"] = "high_entropy_prng"
        data["write_fill"] = "high_entropy_prng_lowbias32"
        data["vram_bw"] = [r for r in data["vram_bw"] if r["op"] in ("ro_default", "wo_streaming", "wo_default")]
        for r in data["vram_bw"]:
            r["size_mib"] = 512
            if source is not None:
                r["profiling_source"] = source
        for key in ("cache_sweep", "slm_bw", "compute_peaks", "gemm_bf16_xmx", "gemv_m1"):
            for r in data[key]:
                if source is not None:
                    r["profiling_source"] = source
                elif "profiling_source" in r:
                    del r["profiling_source"]
        return data

    @staticmethod
    def row_for(md: str, prefix: str, occurrence: int = 0) -> str:
        matches = [ln for ln in md.splitlines() if ln.startswith(prefix)]
        return matches[occurrence]

    def test_device_source_is_qualified_and_shown_everywhere(self) -> None:
        md = render_hardware_md.render(self.full_fixture("device"))
        ro = self.row_for(md, "| `ro_default` |")
        self.assertIn("**Physical GDDR read ceiling**", ro)
        self.assertIn("`device`", ro)
        self.assertIn("`device`", self.row_for(md, "| `read` |"))
        self.assertIn("`device`", self.row_for(md, "| `bf16_xmx_dpas` |"))
        self.assertIn("`device`", self.row_for(md, "| `4096x4096` | 512 |"))
        gemv_line = self.row_for(md, "| `bf16` | `4096x4096` |")
        self.assertIn("`device`", gemv_line)
        cache_line = self.row_for(md, "| `4 MiB` |")
        self.assertEqual(cache_line.count("`device`"), 2)

    def test_host_fallback_never_labeled_physical_ceiling(self) -> None:
        md = render_hardware_md.render(self.full_fixture("host_fallback"))
        for prefix in ("| `ro_default` |", "| `wo_streaming` |"):
            ln = self.row_for(md, prefix)
            self.assertIn("host_fallback", ln)
            self.assertNotIn("Physical GDDR read ceiling", ln)
            self.assertNotIn("**Physical", ln)
        # Host-timed numbers are still shown, honestly tagged, alongside the section's caveat.
        self.assertIn("450.12", self.row_for(md, "| `ro_default` |"))
        self.assertIn("host_fallback", self.row_for(md, "| `read` |"))
        self.assertIn("host_fallback", self.row_for(md, "| `int8_xmx_dpas` |"))
        gemm_ln = self.row_for(md, "| `4096x4096` | 512 |")
        self.assertIn("host_fallback", gemm_ln)
        self.assertIn("250.0", gemm_ln)

    def test_unavailable_and_zero_n_suppress_numbers_and_eff_gbps_zero(self) -> None:
        data = self.full_fixture("unavailable")
        # Even if stale nonzero numbers remain in JSON, unavailable rows must not display them.
        data["gemm_bf16_xmx"][0]["eff_gbps_median"] = 333.3
        md = render_hardware_md.render(data)
        for prefix in ("| `ro_default` |", "| `read` |", "| `bf16_xmx_dpas` |", "| `bf16` | `4096x4096` |"):
            ln = self.row_for(md, prefix)
            self.assertIn("unavailable", ln)
            self.assertIn("`unavailable`", ln)
            self.assertNotIn("Physical GDDR read ceiling", ln)
        gemm_ln = self.row_for(md, "| `4096x4096` | 512 |")
        self.assertIn("unavailable", gemm_ln)
        self.assertNotIn("333.3", gemm_ln)
        self.assertNotIn("55.20", gemm_ln)

        # Explicit n == 0 GEMM rows must render unavailable for eff_gbps_median=0.0 (never "0.0").
        data2 = self.full_fixture("device")
        g = data2["gemm_bf16_xmx"][0]
        g["tfs_stats"] = self.st(0.0, n=0)
        g["ms_stats"] = self.st(0.0, n=0)
        g["eff_gbps_median"] = 0.0
        data2["vram_bw"].append({
            "op": "ro_default", "size_mib": 512, "profiling_source": "device",
            "gbps_stats": self.st(0.0, n=0),
        })
        md2 = render_hardware_md.render(data2)
        gemm_ln2 = self.row_for(md2, "| `4096x4096` | 512 |")
        self.assertEqual(gemm_ln2.count("unavailable"), 3, gemm_ln2)
        self.assertNotIn("| 0.0 |", gemm_ln2)
        # n == 0 ro_default at DRAM-sized size must not be a physical ceiling even with source=device.
        ro_zero = [ln for ln in md2.splitlines()
                   if ln.startswith("| `ro_default` |") and "unavailable" in ln]
        self.assertTrue(ro_zero)
        for ln in ro_zero:
            self.assertNotIn("Physical GDDR read ceiling", ln)

        # n > 0 but zero/invalid latency, missing throughput or zero derived eff_gbps -> unavailable.
        for patch in (
            {"ms_stats": self.st(0.0, n=4)},
            {"tfs_stats": None},
            {"eff_gbps_median": 0.0},
            {"eff_gbps_median": float("nan")},
        ):
            with self.subTest(patch=patch):
                d = self.full_fixture("device")
                d["gemm_bf16_xmx"][0].update(patch)
                ln = self.row_for(render_hardware_md.render(d), "| `4096x4096` | 512 |")
                cols = [c.strip() for c in ln.strip("|").split("|")]
                self.assertEqual(cols[4], "unavailable", ln)

    def test_unknown_legacy_and_mixed_sources_and_legit_zero(self) -> None:
        # Legacy missing profiling_source -> unknown; never labeled a physical ceiling, but values preserved.
        legacy = self.full_fixture(None)
        legacy["schema"] = "b70-hw-calibration.v1"
        md_legacy = render_hardware_md.render(legacy)
        ro_leg = self.row_for(md_legacy, "| `ro_default` |")
        self.assertIn("`unknown`", ro_leg)
        self.assertIn("450.12", ro_leg)
        self.assertNotIn("Physical GDDR read ceiling", ro_leg)
        self.assertIn("`unknown`", self.row_for(md_legacy, "| `read` |"))

        # Mixed sources: cache ro vs rw differ; compute keeps TF/s vs TOP/s and legit measured zero (n>0).
        mixed = self.full_fixture("device")
        mixed["vram_bw"][0]["profiling_source"] = "host_fallback"
        mixed["cache_sweep"][0]["profiling_source"] = "host_fallback"  # ws=4096 ro
        mixed["compute_peaks"][0]["stats"] = self.st(0.0, n=8)
        md_mix = render_hardware_md.render(mixed)
        self.assertNotIn("Physical GDDR read ceiling", self.row_for(md_mix, "| `ro_default` |"))
        self.assertIn("`host_fallback`", self.row_for(md_mix, "| `ro_default` |"))
        c4096 = self.row_for(md_mix, "| `4 KiB` |")
        self.assertIn("`host_fallback`", c4096)
        self.assertIn("`device`", c4096)
        bf16_ln = self.row_for(md_mix, "| `bf16_xmx_dpas` |")
        int8_ln = self.row_for(md_mix, "| `int8_xmx_dpas` |")
        self.assertIn("0.00", bf16_ln)
        self.assertNotIn("unavailable", bf16_ln)
        self.assertIn("`TF/s`", bf16_ln)
        self.assertIn("`TOP/s`", int8_ln)
        self.assertNotIn("TOP/s", bf16_ln)

        # DRAM vs cache working sets: 32 MiB device ro_default is cache-sized; 256 MiB is DRAM-sized.
        dram_vs_cache = self.full_fixture("device")
        dram_vs_cache["vram_bw"].append({
            "op": "ro_default", "size_mib": 32, "profiling_source": "device",
            "gbps_stats": self.st(499.0, n=10),
        })
        md_dc = render_hardware_md.render(dram_vs_cache)
        ro_256 = self.row_for(md_dc, "| `ro_default` |")
        self.assertIn("**Physical GDDR read ceiling**", ro_256)
        # Now with 32 MiB as max only:
        only_small = self.full_fixture("device")
        for r in only_small["vram_bw"]:
            r["size_mib"] = 32
        md_small = render_hardware_md.render(only_small)
        self.assertNotIn("Physical GDDR read ceiling", self.row_for(md_small, "| `ro_default` |"))

    def test_non_int_or_nonpositive_n_and_zero_median_not_ceilings(self) -> None:
        for bad_n in (True, False, 1.5, "10", 0, -3):
            with self.subTest(n=bad_n):
                self.assertFalse(render_hardware_md.has_positive_n({"n": bad_n, "median": 10.0}))
        self.assertTrue(render_hardware_md.has_positive_n({"n": 5, "median": 10.0}))
        self.assertEqual(render_hardware_md.stat_text({"n": -1, "median": 12.3}), "unavailable")
        self.assertEqual(render_hardware_md.stat_text({"n": 0, "median": 12.3}), "unavailable")
        self.assertEqual(render_hardware_md.stat_text({"n": 4, "median": 12.3}), "12.30")

        for bad_med in (0.0, -5.0):
            data = self.full_fixture("device")
            for r in data["vram_bw"]:
                if r["op"] in ("ro_default", "wo_streaming"):
                    r["gbps_stats"] = self.st(bad_med, n=8)
            md = render_hardware_md.render(data)
            ro = self.row_for(md, "| `ro_default` |")
            wo = self.row_for(md, "| `wo_streaming` |")
            self.assertNotIn("Physical GDDR read ceiling", ro)
            self.assertNotIn("physical DRAM write ceiling reference", wo)
            self.assertIn("not a device-measured write ceiling", wo)

    def test_launch_sync_bursts_profiling_source_and_row_stat_text(self) -> None:
        data = self.full_fixture("device")
        data["launch_sync"]["bursts"] = [
            {"n": 10, "profiling_source": "device",
             "submit_us_per_k": self.st(21.2), "wall_us_per_k": self.st(21.5),
             "gpu_kernel_dur_us": self.st(0.612), "gpu_inter_kernel_gap_us": self.st(20.125)},
            {"n": 50, "profiling_source": "unavailable",
             "submit_us_per_k": self.st(22.2), "wall_us_per_k": self.st(22.5),
             "gpu_kernel_dur_us": self.st(9.99), "gpu_inter_kernel_gap_us": self.st(8.88)},
        ]
        md = render_hardware_md.render(data)
        self.assertIn(
            "| Burst N | Submit µs/kernel | Wall µs/kernel | GPU kernel µs | GPU inter-kernel gap µs | Profiling source |",
            md,
        )
        b_dev = self.row_for(md, "| 10 | ")
        self.assertEqual(b_dev, "| 10 | 21.200 | 21.500 | 0.612 | 20.125 | `device` |")
        b_unav = self.row_for(md, "| 50 | ")
        self.assertEqual(b_unav, "| 50 | 22.200 | 22.500 | unavailable | unavailable | `unavailable` |")


class Phase0aCalibrationRenderRegressionTest(unittest.TestCase):
    """Phase 0a regressions: GDDR ceiling floor, n=0.0/false, PRNG label, versions, split timing domains."""

    def st(self, med: float, n: int = 10) -> dict:
        return {"n": n, "min": med, "p10": med, "median": med, "mean": med, "p90": med, "max": med}

    @staticmethod
    def ro_rows(md: str) -> list[str]:
        return [ln for ln in md.splitlines() if ln.startswith("| `ro_default` |")]

    def test_64_mib_is_never_physical_gddr_ceiling(self) -> None:
        data = make_b50_fixture()
        data["input_fill"] = "high_entropy_prng"
        data["write_fill"] = "high_entropy_prng_lowbias32"
        for r in data["vram_bw"]:
            r["size_mib"] = 64
            r["profiling_source"] = "device"
        md = render_hardware_md.render(data)
        for ln in self.ro_rows(md):
            self.assertNotIn("Physical GDDR read ceiling", ln)
            self.assertIn("partial-L2", ln)

        # 128 MiB (>= DRAM_RESIDENT_MIN_MIB) device-measured row still qualifies.
        for r in data["vram_bw"]:
            r["size_mib"] = 128
        md128 = render_hardware_md.render(data)
        self.assertIn("**Physical GDDR read ceiling**", self.ro_rows(md128)[0])
        self.assertEqual(render_hardware_md.DRAM_RESIDENT_MIN_MIB, 128)

    def test_device_row_missing_explicit_n_is_not_physical_ceiling(self) -> None:
        data = make_b50_fixture()
        for r in data["vram_bw"]:
            r["size_mib"] = 512
            r["profiling_source"] = "device"
        # Codex repro: median present, no "n" key, tagged device.
        for r in data["vram_bw"]:
            r["gbps_stats"] = {"median": 12.3}
        md = render_hardware_md.render(data)
        for ln in self.ro_rows(md):
            self.assertNotIn("**Physical GDDR read ceiling**", ln)

        for bad_n in (0.0, False, True, -1.0, 5.0, "10"):
            data["vram_bw"][0]["gbps_stats"] = {"n": bad_n, "median": 450.12}
            self.assertEqual(render_hardware_md.stat_text({"n": bad_n, "median": 12.3}), "unavailable")
            self.assertEqual(render_hardware_md.stat_text({"n": bad_n, "median": 12.3}, "median", 3), "unavailable")
        # Non-nested stat_text calls (PCIe, launch_sync) also suppress n=0.0 and n=False.
        data2 = make_b50_fixture()
        data2["launch_sync"]["single_submit_wait_us"] = {"n": 0.0, "median": 28.31, "min": 1, "p90": 2, "max": 3}
        data2["pcie_transfer"][0]["gbps_stats"] = {"n": False, "median": 26.8, "min": 1, "max": 2}
        md2 = render_hardware_md.render(data2)
        self.assertNotIn("28.31", md2)
        self.assertNotIn("26.800", md2)

    def test_prng_label_and_legacy_fill_provenance(self) -> None:
        legacy = make_b50_fixture()  # no input_fill metadata -> legacy/unverified
        md_leg = render_hardware_md.render(legacy)
        self.assertNotIn("Measured on an idle GPU with **high-entropy PRNG incompressible fills**", md_leg)
        self.assertIn("not recorded as high-entropy PRNG", md_leg)
        self.assertIn("FlatCCS", md_leg)
        self.assertIn("legacy or unverified fill file", md_leg)

        legacy["input_fill"] = "uniform_0x3c"
        md_uni = render_hardware_md.render(legacy)
        self.assertIn("not recorded as high-entropy PRNG", md_uni)

        prng = make_b50_fixture()
        prng["input_fill"] = "high_entropy_prng"
        prng["write_fill"] = "high_entropy_prng_lowbias32"
        md_prng = render_hardware_md.render(prng)
        self.assertIn("Measured on an idle GPU with **high-entropy PRNG incompressible fills**", md_prng)
        self.assertIn("input_fill=high_entropy_prng", md_prng)

    def test_compiler_and_ocloc_versions_and_ikc_profile_schema(self) -> None:
        data = make_b50_fixture()
        data["compiler_version"] = "Intel(R) oneAPI DPC++ Compiler 2025.3.2 (clang 21.1.0)"
        data["ocloc_version"] = "26.44.40734.8"
        data["hw_profile"] = {
            "schema": "ikc.hw-profile.v1",
            "compiler_version": "Intel(R) oneAPI DPC++ Compiler 2025.3.2",
            "ocloc_version": "26.44.40734.8",
        }
        md = render_hardware_md.render(data)
        self.assertIn("| Compiler version | `Intel(R) oneAPI DPC++ Compiler 2025.3.2 (clang 21.1.0)` |", md)
        self.assertIn("| ocloc version | `26.44.40734.8` |", md)

        # Standalone ikc.hw-profile.v1 schema also renders cleanly.
        data2 = make_b50_fixture()
        data2["schema"] = "ikc.hw-profile.v1"
        data2["hw_profile"] = {"schema": "ikc.hw-profile.v1", "compiler_version": "c1", "ocloc_version": "o1"}
        md2 = render_hardware_md.render(data2)
        self.assertIn("schema `ikc.hw-profile.v1`", md2)
        self.assertIn("| Compiler version | `c1` |", md2)
        self.assertIn("| ocloc version | `o1` |", md2)

        # Missing versions render '-' rather than 'None' or 'False'.
        data3 = make_b50_fixture()
        data3["compiler_version"] = False
        md3 = render_hardware_md.render(data3)
        self.assertIn("| Compiler version | - |", md3)
        self.assertNotIn("`False`", md3)

    def test_separated_host_fallback_and_dropped_device_timestamps(self) -> None:
        data = make_b50_fixture()
        data["input_fill"] = "high_entropy_prng"
        data["write_fill"] = "high_entropy_prng_lowbias32"
        for r in data["vram_bw"]:
            r["size_mib"] = 512
            r["profiling_source"] = "device"
            r["dropped_device_samples"] = 0
            r["gpu_ms_stats"] = self.st(0.5, n=10)
            r["host_ms_stats"] = self.st(0.7, n=10)
        md = render_hardware_md.render(data)
        self.assertIn("**Physical GDDR read ceiling**", self.ro_rows(md)[0])
        self.assertIn("never mixed", md)

        # A row tagged device but reporting dropped device samples is NOT clean device-measured data.
        data["vram_bw"][0]["dropped_device_samples"] = 2
        data["vram_bw"][0]["gbps_stats"] = self.st(450.12, n=10)
        md_drop = render_hardware_md.render(data)
        self.assertNotIn("Physical GDDR read ceiling", self.ro_rows(md_drop)[0])
        self.assertIn("unavailable", self.ro_rows(md_drop)[0])

        # host_fallback rows show host stats tagged host_fallback and never claim a physical ceiling.
        data["vram_bw"][0]["profiling_source"] = "host_fallback"
        data["vram_bw"][0]["dropped_device_samples"] = 10
        md_host = render_hardware_md.render(data)
        self.assertIn("`host_fallback`", self.ro_rows(md_host)[0])
        self.assertNotIn("Physical GDDR read ceiling", self.ro_rows(md_host)[0])

    def test_uniform_fill_never_earns_read_or_write_ceiling_labels(self) -> None:
        import copy
        base = make_b50_fixture()
        for r in base["vram_bw"]:
            r["size_mib"] = 512
            r["profiling_source"] = "device"
            r["dropped_device_samples"] = 0

        uniform = copy.deepcopy(base)
        uniform["input_fill"] = "uniform_0x3c"
        uniform["write_fill"] = "uniform_0x3c"
        md = render_hardware_md.render(uniform)
        ro = next(ln for ln in md.splitlines() if ln.startswith("| `ro_default` |"))
        wo = next(ln for ln in md.splitlines() if ln.startswith("| `wo_streaming` |"))
        self.assertNotIn("Physical GDDR read ceiling", ro)
        self.assertNotIn("physical DRAM write ceiling reference", wo)
        self.assertIn("input fill not verified high-entropy PRNG", ro)
        self.assertIn("write fill not verified high-entropy PRNG", wo)

        # Missing PRNG write_fill only blocks write ceilings; missing PRNG input_fill only blocks read ceilings.
        partial_r = copy.deepcopy(base)
        partial_r["input_fill"] = "high_entropy_prng"
        partial_r["write_fill"] = "uniform_0x3c"
        md_r = render_hardware_md.render(partial_r)
        ro_r = next(ln for ln in md_r.splitlines() if ln.startswith("| `ro_default` |"))
        wo_r = next(ln for ln in md_r.splitlines() if ln.startswith("| `wo_streaming` |"))
        self.assertIn("Physical GDDR read ceiling", ro_r)
        self.assertNotIn("physical DRAM write ceiling reference", wo_r)

        partial_w = copy.deepcopy(base)
        partial_w["input_fill"] = "uniform_0x3c"
        partial_w["write_fill"] = "high_entropy_prng_lowbias32"
        md_w = render_hardware_md.render(partial_w)
        ro_w = next(ln for ln in md_w.splitlines() if ln.startswith("| `ro_default` |"))
        wo_w = next(ln for ln in md_w.splitlines() if ln.startswith("| `wo_streaming` |"))
        self.assertNotIn("Physical GDDR read ceiling", ro_w)
        self.assertIn("physical DRAM write ceiling reference", wo_w)

        # Legacy missing input_fill on a device row is also not a physical read ceiling.
        md_leg = render_hardware_md.render(base)
        ro_leg = next(ln for ln in md_leg.splitlines() if ln.startswith("| `ro_default` |"))
        self.assertNotIn("Physical GDDR read ceiling", ro_leg)

    def test_dropped_device_samples_strict_validation_and_derived_metrics(self) -> None:
        import copy
        base = make_b50_fixture()
        base["input_fill"] = "high_entropy_prng"
        base["write_fill"] = "high_entropy_prng_lowbias32"
        base["vram_bw"][0].update(size_mib=512, profiling_source="device", dropped_device_samples=0)
        g = base["gemm_bf16_xmx"][0]
        g.update(profiling_source="device", dropped_device_samples=0)
        md0 = render_hardware_md.render(base)
        ro0 = next(ln for ln in md0.splitlines() if ln.startswith("| `ro_default` |"))
        self.assertIn("Physical GDDR read ceiling", ro0)
        gemm0 = next(ln for ln in md0.splitlines() if ln.startswith("| `4096x4096` | 512 |"))
        self.assertIn("250.0", gemm0)

        for bad in (1, 2, 1.0, 0.0, True, False, "1", None, -1, -2.0):
            with self.subTest(dropped=bad):
                d = copy.deepcopy(base)
                d["vram_bw"][0]["dropped_device_samples"] = bad
                d["gemm_bf16_xmx"][0]["dropped_device_samples"] = bad
                md = render_hardware_md.render(d)
                ro = next(ln for ln in md.splitlines() if ln.startswith("| `ro_default` |"))
                self.assertNotIn("Physical GDDR read ceiling", ro)
                self.assertIn("unavailable", ro)
                gemm_ln = next(ln for ln in md.splitlines() if ln.startswith("| `4096x4096` | 512 |"))
                cols = [c.strip() for c in gemm_ln.strip("|").split("|")]
                self.assertEqual(cols[4], "unavailable", gemm_ln)
                self.assertNotIn("250.0", gemm_ln)
                self.assertEqual(render_hardware_md.gemm_eff_gbps_text(d["gemm_bf16_xmx"][0]), "unavailable")

        # Device GEMM row with positive drops suppresses eff_gbps_median even if stats are nonzero.
        d_pos = copy.deepcopy(base)
        d_pos["gemm_bf16_xmx"][0]["dropped_device_samples"] = 3
        self.assertEqual(render_hardware_md.gemm_eff_gbps_text(d_pos["gemm_bf16_xmx"][0]), "unavailable")

    def test_driver_version_resolution_and_actual_ikc_hw_profile_shape(self) -> None:
        # Exact shape emitted by xe_calib.cpp's "hw_profile" object, rendered standalone as ikc.hw-profile.v1.
        emitted_profile = {
            "schema": "ikc.hw-profile.v1",
            "compiler_version": "Intel(R) oneAPI DPC++ Compiler 2026.1.1",
            "ocloc_version": "26.44.40734.11",
            "driver_version": "1.18.40734+11",
            "aot_target": "bmg_g31",
        }
        md_standalone = render_hardware_md.render(emitted_profile)
        self.assertIn("| Driver version | 1.18.40734+11 |", md_standalone)
        self.assertIn("| Compiler version | `Intel(R) oneAPI DPC++ Compiler 2026.1.1` |", md_standalone)
        self.assertIn("| ocloc version | `26.44.40734.11` |", md_standalone)

        # Full xe-calib.v1 shape nests that profile under "hw_profile".
        full = make_b50_fixture()
        full["hw_profile"] = dict(emitted_profile)
        full["device"].pop("driver_version", None)
        full["driver_version"] = "top-level-driver"
        md_full = render_hardware_md.render(full)
        self.assertIn("| Driver version | top-level-driver |", md_full)

        full["device"]["driver_version"] = "device-driver"
        md_dev = render_hardware_md.render(full)
        self.assertIn("| Driver version | device-driver |", md_dev)

        del full["device"]["driver_version"]
        del full["driver_version"]
        md_hw = render_hardware_md.render(full)
        self.assertIn("| Driver version | 1.18.40734+11 |", md_hw)

    def test_gemv_renders_actual_flush_bytes_not_hardcoded_128_mib(self) -> None:
        data = make_b50_fixture()
        data["gemv_m1"][0].update(flush_bytes=16 * 1024 * 1024, flush_mode="unavailable")
        md = render_hardware_md.render(data)
        gemv_hdr = next(ln for ln in md.splitlines() if ln.startswith("Naive `M=1`"))
        self.assertIn("16 MiB", gemv_hdr)
        self.assertNotIn("128 MiB", gemv_hdr)
        self.assertIn("flush_mode", gemv_hdr)
        self.assertIn("unavailable", gemv_hdr)

        data2 = make_b50_fixture()
        data2["gemv_m1"][0].update(flush_bytes=192 * 1024 * 1024, flush_mode="read_only_cold_dram")
        md2 = render_hardware_md.render(data2)
        gemv_hdr2 = next(ln for ln in md2.splitlines() if ln.startswith("Naive `M=1`"))
        self.assertIn("192 MiB", gemv_hdr2)
        self.assertIn("read_only_cold_dram", gemv_hdr2)


if __name__ == "__main__":
    unittest.main()
