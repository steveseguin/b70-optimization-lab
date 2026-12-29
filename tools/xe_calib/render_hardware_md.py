#!/usr/bin/env python3
"""Render xe_calib / b70_hw_calib JSON into a playbook/hardware/<arch>.md-style report.

Accepts both schema 'xe-calib.v1' and 'b70-hw-calibration.v1'. Pure stdlib.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMAS = {"xe-calib.v1", "b70-hw-calibration.v1", "ikc.hw-profile.v1"}

OP_ORDER = [
    "ro_default",
    "ro_streaming",
    "wo_streaming",
    "wo_default",
    "copy_default",
    "copy_streaming",
    "triad_streaming",
    "sycl_memcpy_d2d",
]

OP_NOTES = {
    "ro_default": "Read-only, default cache hint; physical GDDR read ceiling reference (at DRAM-resident size)",
    "ro_streaming": "Read-only, L1 streaming + L2 uncached hint",
    "wo_streaming": "Write-only streaming; physical DRAM write ceiling reference at DRAM-resident sizes",
    "wo_default": "L2 coalescing artifact (write-combining / dirty-line coalescing) — NOT a DRAM write ceiling",
    "copy_default": "1R + 1W device copy, default hint",
    "copy_streaming": "1R + 1W device copy, streaming hints",
    "triad_streaming": "2R + 1W triad, streaming hints",
    "sycl_memcpy_d2d": "SYCL runtime device-to-device memcpy",
}

# Minimum working-set size treated as DRAM-resident for physical GDDR ceiling labels. B70 has ~24 MiB of L2
# and still shows partial-L2 hits at 64 MiB (cyclic ~5,335 GB/s vs ~596.9 GB/s single-pass DRAM). 64 MiB is
# therefore never labeled a physical GDDR read ceiling; require >= 128 MiB.
DRAM_RESIDENT_MIN_MIB = 128
PROFILING_SOURCES = ("device", "host_fallback", "unavailable")
PRNG_INPUT_FILLS = ("high_entropy_prng", "high_entropy_prng_lowbias32")
PRNG_WRITE_FILLS = ("high_entropy_prng_lowbias32", "high_entropy_prng")


def is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def is_int(val: Any) -> bool:
    return type(val) is int


def fnum(val: Any, prec: int = 2) -> str:
    if not is_num(val):
        return "-"
    return f"{float(val):.{prec}f}"


def med(obj: Any) -> Any:
    if isinstance(obj, dict):
        return obj.get("median")
    if is_num(obj):
        return obj
    return None


def stat_field(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return None


def stat_text(st: Any, key: str = "median", prec: int = 2) -> str:
    """Format one stats field; explicit n must be an int > 0 (rejects n=0.0, n=False, negative n) else unavailable."""
    if isinstance(st, dict) and "n" in st:
        n = st["n"]
        if not is_int(n) or n <= 0:
            return "unavailable"
    val = st.get(key) if isinstance(st, dict) else (st if key == "median" else None)
    out = fnum(val, prec)
    if out == "-" and isinstance(st, dict):
        return "unavailable"
    return out


def human_bytes(n: Any) -> str:
    if not is_num(n):
        return "-"
    v = float(n)
    if v >= (1 << 30):
        return f"{v / float(1 << 30):.2f} GiB"
    if v >= (1 << 20):
        return f"{v / float(1 << 20):.0f} MiB"
    if v >= (1 << 10):
        return f"{v / float(1 << 10):.0f} KiB"
    return f"{int(v)} B"


def ws_label(ws_bytes: Any) -> str:
    if not is_num(ws_bytes):
        return "-"
    b = int(ws_bytes)
    if b % (1 << 20) == 0:
        return f"{b >> 20} MiB"
    if b % (1 << 10) == 0:
        return f"{b >> 10} KiB"
    return f"{b} B"


def size_mib_label(size_mib: Any) -> str:
    if is_num(size_mib):
        if size_mib < 1:
            return f"{size_mib * 1024:.0f} KiB"
        return f"{size_mib:g} MiB"
    return "-"


def mib_budget_text(val: Any) -> str:
    if is_num(val):
        return f"{val:g} MiB" if isinstance(val, float) else f"{val} MiB"
    return "-"


def prefer_largest(rows: list[dict[str, Any]], key: str) -> Any:
    vals = [r.get(key) for r in rows if isinstance(r, dict) and is_num(r.get(key))]
    return max(vals) if vals else None


def profiling_source_of(row: Any) -> str:
    """Normalize a row's profiling_source to device | host_fallback | unavailable | unknown (legacy/missing)."""
    if isinstance(row, dict) and row.get("profiling_source") in PROFILING_SOURCES:
        return str(row["profiling_source"])
    return "unknown"


def has_positive_n(st: Any) -> bool:
    """Explicit n must be an int > 0 (never bool/float/str or <= 0); legacy stats without n fall back."""
    if isinstance(st, dict) and "n" in st:
        n = st.get("n")
        return is_int(n) and n > 0
    return True


def has_dropped_device_samples(row: Any) -> bool:
    """True when a row reports positive drops or an explicit drop count that is not exact int 0 (rejects 1.0/bool/str)."""
    if not isinstance(row, dict):
        return False
    for key in ("dropped_device_samples", "dropped_device_count"):
        if key in row:
            v = row[key]
            if not is_int(v) or v != 0:
                return True
    return False


def row_stat_text(row: dict[str, Any], st: Any, key: str = "median", prec: int = 2) -> str:
    """Format a stat belonging to a timed row, suppressing unavailable / n=0 / mixed-domain placeholders."""
    src = profiling_source_of(row)
    if src == "unavailable" or not has_positive_n(st):
        return "unavailable"
    # A row tagged "device" that reports dropped device samples is not a clean device-timestamped measurement.
    if src == "device" and has_dropped_device_samples(row):
        return "unavailable"
    return stat_text(st, key, prec)


def is_device_measured_row(row: dict[str, Any], st: Any) -> bool:
    """True only for device-timestamped rows with explicit n>0, no dropped device samples and positive median."""
    if profiling_source_of(row) != "device" or has_dropped_device_samples(row):
        return False
    if not (isinstance(st, dict) and is_int(st.get("n")) and st["n"] > 0):
        return False
    m = med(st)
    if not (is_num(m) and float(m) > 0.0):
        return False
    return row_stat_text(row, st, "median") not in ("unavailable", "-")


def gemm_eff_gbps_text(row: dict[str, Any]) -> str:
    """Derived GEMM effective GB/s is unavailable unless n>0 and latency/throughput are positive and valid."""
    src = profiling_source_of(row)
    if src == "unavailable" or (src == "device" and has_dropped_device_samples(row)):
        return "unavailable"
    ms_st = row.get("ms_stats")
    tfs_st = row.get("tfs_stats")
    if not has_positive_n(ms_st) or not has_positive_n(tfs_st):
        return "unavailable"
    ms_med = med(ms_st)
    tfs_med = med(tfs_st)
    eff = row.get("eff_gbps_median")
    if not (is_num(ms_med) and float(ms_med) > 0.0):
        return "unavailable"
    if not (is_num(tfs_med) and float(tfs_med) > 0.0):
        return "unavailable"
    if not (is_num(eff) and float(eff) > 0.0):
        return "unavailable"
    return fnum(eff, 1)



def render(data: dict[str, Any], title: str | None = None) -> str:
    schema = data.get("schema")
    if schema not in SUPPORTED_SCHEMAS:
        raise ValueError(f"Unsupported calibration schema {schema!r}; expected one of {sorted(SUPPORTED_SCHEMAS)}")

    dev = data.get("device") if isinstance(data.get("device"), dict) else {}
    dev_name = str(dev.get("name", "Unknown Intel XPU"))
    bdf = data.get("pci_bdf") or dev.get("pci_bdf") or "unspecified"
    quick = bool(data.get("quick", False))
    if title is None:
        title = f"Hardware Calibration: {dev_name} ({bdf})"

    lines: list[str] = [f"# {title}", ""]
    hw_profile = data.get("hw_profile") if isinstance(data.get("hw_profile"), dict) else {}
    compiler_ver = data.get("compiler_version") or hw_profile.get("compiler_version")
    ocloc_ver = data.get("ocloc_version") or hw_profile.get("ocloc_version")
    input_fill = data.get("input_fill")
    write_fill = data.get("write_fill")
    prng_recorded = isinstance(input_fill, str) and input_fill in PRNG_INPUT_FILLS
    write_prng_recorded = isinstance(write_fill, str) and write_fill in PRNG_WRITE_FILLS
    driver_ver = next(
        (v for v in (dev.get("driver_version"), data.get("driver_version"), hw_profile.get("driver_version"))
         if isinstance(v, str) and v),
        "-",
    )

    meta_bits = [f"schema `{schema}`"]
    if data.get("tool_version"):
        meta_bits.append(f"tool `{data['tool_version']}`")
    if data.get("aot_target"):
        meta_bits.append(f"target `{data['aot_target']}`")
    if isinstance(compiler_ver, str) and compiler_ver:
        meta_bits.append(f"compiler `{compiler_ver}`")
    if isinstance(ocloc_ver, str) and ocloc_ver:
        meta_bits.append(f"ocloc `{ocloc_ver}`")
    meta_bits.append(f"quick=`{str(quick).lower()}`")
    lines.append("Generated by `xe_calib` / `render_hardware_md.py` (" + ", ".join(meta_bits) + ").")
    lines.append("")

    # 1. Identity
    lines += ["## 1. Device Identity & Memory Budget", "", "| Field | Value |", "| --- | --- |"]
    gmem = dev.get("global_mem_bytes")
    lmem = dev.get("local_mem_bytes")
    vram_budget_raw = data.get("max_vram_mib")
    pcie_default = 256 if schema == "b70-hw-calibration.v1" else None
    pcie_budget_raw = data["max_pcie_mib"] if "max_pcie_mib" in data else pcie_default
    vram_budget = mib_budget_text(vram_budget_raw)
    sysfs_verified = data.get("sysfs_bdf_verified")
    sysfs_verified_str = "true" if sysfs_verified is True else ("false" if sysfs_verified is False else "-")
    identity_rows = [
        ("Device", dev_name),
        ("PCI BDF", f"`{bdf}`"),
        ("sysfs BDF verified", f"`{sysfs_verified_str}`"),
        ("Driver version", driver_ver),
        ("Compiler version", f"`{compiler_ver}`" if isinstance(compiler_ver, str) and compiler_ver else "-"),
        ("ocloc version", f"`{ocloc_ver}`" if isinstance(ocloc_ver, str) and ocloc_ver else "-"),
        ("Compute units (SYCL max_compute_units)", dev.get("max_compute_units") if dev.get("max_compute_units") is not None and not isinstance(dev.get("max_compute_units"), bool) else "-"),
        ("Global memory", f"{human_bytes(gmem)}" + (f" (`{gmem}` bytes)" if is_int(gmem) else "")),
        ("Local (SLM) memory", f"{human_bytes(lmem)}" + (f" (`{lmem}` bytes)" if is_int(lmem) else "")),
        ("Max work-group size", dev.get("max_work_group_size") if dev.get("max_work_group_size") is not None and not isinstance(dev.get("max_work_group_size"), bool) else "-"),
        ("Max clock", f"{dev['max_clock_mhz']} MHz" if is_num(dev.get("max_clock_mhz")) else "-"),
        ("AOT target / mode", f"`{data.get('aot_target', 'b70-hw-calibration')}`" + (" (`--quick`)" if quick else "")),
        ("Working-set budget (`max_vram_mib`)", (f"{vram_budget} (capped at <=25% of global memory)" if is_num(vram_budget_raw) else "-")),
        ("PCIe size budget (`max_pcie_mib`)", mib_budget_text(pcie_budget_raw)),
    ]
    for k, v in identity_rows:
        lines.append(f"| {k} | {v} |")
    mp = data.get("memory_plan")
    if isinstance(mp, dict) and mp.get("shared_buffer_mib") is not None and not isinstance(mp.get("shared_buffer_mib"), bool):
        lines.append(
            f"| Shared buffer plan | `{mp['shared_buffer_mib']}` MiB per shared buffer (all device buffers fit within budget) |"
        )
    lines.append("")

    # 2. DRAM ceilings
    vram_rows = data.get("vram_bw") if isinstance(data.get("vram_bw"), list) else []
    vram_rows = [r for r in vram_rows if isinstance(r, dict)]
    lines += ["## 2. Sustained DRAM & Copy Bandwidth", ""]
    if vram_rows:
        # Select the actual largest measured working set (never hardcode 512 or 256 MiB).
        pref_size = prefer_largest(vram_rows, "size_mib")
        primary = [r for r in vram_rows if is_num(r.get("size_mib")) and r.get("size_mib") == pref_size]
        order_map = {op: i for i, op in enumerate(OP_ORDER)}
        primary.sort(key=lambda r: order_map.get(str(r.get("op")), 99))
        dram_sized = is_num(pref_size) and float(pref_size) >= DRAM_RESIDENT_MIN_MIB
        if prng_recorded:
            lead = (
                f"Measured on an idle GPU with **high-entropy PRNG incompressible fills** "
                f"(recorded `input_fill={data.get('input_fill')}`) at `{size_mib_label(pref_size)}` working set:"
            )
        else:
            lead = (
                f"Working set `{size_mib_label(pref_size)}` — input fill provenance is **not recorded as high-entropy PRNG** "
                "(legacy or unverified fill file); do not assume fills were FlatCCS-incompressible:"
            )
        lines += [
            lead,
            "",
            f"Physical DRAM ceilings additionally require working set `>= {DRAM_RESIDENT_MIN_MIB} MiB` (well above ~24 MiB L2; "
            "64 MiB still has partial-L2 hits and is never labeled a physical GDDR ceiling). "
            "Only `profiling_source=device` rows with explicit integer `n > 0` and zero dropped device samples are device-timestamped; "
            "`host_fallback`, `unavailable` and legacy `unknown` rows are never physical DRAM ceilings. "
            "In new files `gbps_stats` matches `profiling_source`, while `gpu_ms_stats` holds device-only samples and `host_ms_stats` host-wall-only samples (never mixed).",
            "",
            f"| Operation (`{size_mib_label(pref_size)}` working set) | Median GB/s | Max GB/s | Min GB/s | Profiling source | Interpretation |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
        for r in primary:
            op = str(r.get("op", "?"))
            st = r.get("gbps_stats")
            src = profiling_source_of(r)
            measured = has_positive_n(st) and row_stat_text(r, st, "median") not in ("unavailable", "-")
            note = OP_NOTES.get(op, "")
            if op == "ro_default":
                if dram_sized and is_device_measured_row(r, st) and prng_recorded:
                    note = "**Physical GDDR read ceiling** (primary reference)"
                elif not dram_sized:
                    note = (f"Default-hint read below the {DRAM_RESIDENT_MIN_MIB} MiB DRAM-residency floor "
                            "(cache/partial-L2 working set) — not a physical GDDR ceiling")
                elif not is_device_measured_row(r, st):
                    note = (f"Default-hint read at DRAM-sized working set — NOT a device-measured ceiling "
                            f"(profiling_source={src}, samples {'present' if measured else 'unavailable'})")
                else:
                    note = ("Default-hint read at DRAM-sized working set — NOT a physical ceiling "
                            f"(input fill not verified high-entropy PRNG: input_fill={input_fill!r})")
            elif op == "wo_streaming":
                if not dram_sized:
                    note = (f"Write-only streaming below the {DRAM_RESIDENT_MIN_MIB} MiB DRAM-residency floor "
                            "— not a physical DRAM write ceiling")
                elif not is_device_measured_row(r, st):
                    note = f"Write-only streaming (not a device-measured write ceiling; profiling_source={src})"
                elif not write_prng_recorded:
                    note = ("Write-only streaming at DRAM-sized working set — NOT a write ceiling "
                            f"(write fill not verified high-entropy PRNG: write_fill={write_fill!r})")
            if op == "wo_default" and not measured:
                note = "L2 coalescing artifact — NOT a DRAM write ceiling (no valid timed samples)"
            lines.append(
                f"| `{op}` | **{row_stat_text(r, st, 'median', 2)}** | {row_stat_text(r, st, 'max', 2)} | "
                f"{row_stat_text(r, st, 'min', 2)} | `{src}` | {note} |"
            )
        other_sizes = sorted({r.get("size_mib") for r in vram_rows
                              if is_num(r.get("size_mib")) and r.get("size_mib") != pref_size})
        for sz in other_sizes:
            by_op = {str(r.get("op")): r for r in vram_rows if is_num(r.get("size_mib")) and r.get("size_mib") == sz}

            def cross(op_name: str) -> str:
                row = by_op.get(op_name)
                if row is None:
                    return "unavailable"
                return f"{row_stat_text(row, row.get('gbps_stats'))} (`{profiling_source_of(row)}`)"

            lines.append(
                f"\nCross-check at `{size_mib_label(sz)}`: `ro_default` {cross('ro_default')} GB/s, "
                f"`wo_streaming` {cross('wo_streaming')} GB/s, `copy_default` {cross('copy_default')} GB/s."
            )
    else:
        lines.append("_Not measured (vram section not selected)._")
    lines += [
        "",
        "**Mandatory bandwidth caveats (read before using these numbers in rooflines):**",
        "",
        "- **FlatCCS lossless compression and fill provenance:** Intel GPUs transparently compress clean/compressible memory contents. "
        "Uniform or repeating buffer fills (including lane-broadcast `seed + gid` or constant `0x3c` byte fills) compress under **FlatCCS** and can "
        "report fake `~1,000+ GB/s` DRAM bandwidth. Builds of `xe_calib` that record `input_fill=high_entropy_prng` fill buffers and timed "
        "write-only kernels with nonrepeating lowbias32 PRNG values and SplitMix64 PRNG activations so lines "
        "are high-entropy and incompressible; legacy or unrecorded `input_fill` files above do NOT carry that PRNG guarantee — "
        "never compare FlatCCS-inflated or fill-unverified runs against PRNG physical ceilings.",
        "- **`wo_default` L2 coalescing artifact and cache-sized working sets:** `wo_default` is an L2 coalescing artifact "
        "(write-combining / L2 dirty-line coalescing), and cache-sized working sets are not physical DRAM ceilings. "
        "Never use `wo_default` as a DRAM write ceiling or write floor, and only quote working sets well above cache "
        "capacity as physical DRAM ceilings. Use `wo_streaming` for write-only streaming and `copy_default` / "
        "`sycl_memcpy_d2d` for 1R+1W traffic.",
        "- **Protocol separation:** `--quick` runs fewer reps and shorter bursts; compare full non-quick runs of the same "
        "protocol, working-set size, and device clock state rather than averaging across protocols.",
        "",
    ]

    # 3. Cache & SLM
    cache_rows = data.get("cache_sweep") if isinstance(data.get("cache_sweep"), list) else []
    cache_rows = [r for r in cache_rows if isinstance(r, dict)]
    slm_rows = data.get("slm_bw") if isinstance(data.get("slm_bw"), list) else []
    slm_rows = [r for r in slm_rows if isinstance(r, dict)]
    lines += ["## 3. Cache Hierarchy & SLM Bandwidth", ""]
    if cache_rows:
        by_ws: dict[int, dict[str, Any]] = {}
        for r in cache_rows:
            ws = r.get("ws_bytes")
            if is_int(ws):
                by_ws.setdefault(ws, {})[str(r.get("mode"))] = r
        if by_ws:
            lines += [
                "| Working set | Read-only median GB/s | RO profiling_source | Read-write median GB/s | RW profiling_source |",
                "| --- | ---: | --- | ---: | --- |",
            ]
            for ws in sorted(by_ws):
                entry = by_ws[ws]
                ro_r = entry.get("ro", {})
                rw_r = entry.get("rw", {})
                ro_src = profiling_source_of(ro_r) if ro_r else "unavailable"
                rw_src = profiling_source_of(rw_r) if rw_r else "unavailable"
                ro_val = row_stat_text(ro_r, ro_r.get("gbps_stats")) if ro_r else "unavailable"
                rw_val = row_stat_text(rw_r, rw_r.get("gbps_stats")) if rw_r else "unavailable"
                lines.append(
                    f"| `{ws_label(ws)}` | {ro_val} | `{ro_src}` | {rw_val} | `{rw_src}` |"
                )
            lines.append("")
        else:
            lines += ["_Cache sweep not measured._", ""]
    else:
        lines += ["_Cache sweep not measured._", ""]
    if slm_rows:
        lines += ["| SLM mode | Median TB/s | Max TB/s | Min TB/s | Profiling source |", "| --- | ---: | ---: | ---: | --- |"]
        for r in slm_rows:
            st = r.get("tbps_stats")
            lines.append(
                f"| `{r.get('mode', '?')}` | **{row_stat_text(r, st, 'median', 3)}** | "
                f"{row_stat_text(r, st, 'max', 3)} | {row_stat_text(r, st, 'min', 3)} | "
                f"`{profiling_source_of(r)}` |"
            )
    elif data.get("schema") == "b70-hw-calibration.v1":
        lines.append("_SLM bandwidth unavailable in source._")
    else:
        lines.append("_SLM bandwidth not measured or skipped (insufficient local memory)._")
    lines.append("")

    # 4. Compute peaks (+ GEMM/GEMV)
    peaks = data.get("compute_peaks") if isinstance(data.get("compute_peaks"), list) else []
    peaks = [r for r in peaks if isinstance(r, dict)]
    lines += ["## 4. Compute Peaks, GEMM & GEMV", ""]
    if peaks:
        lines += [
            "| Compute engine / kernel | Peak median | Max | Unit | Profiling source |",
            "| --- | ---: | ---: | --- | --- |",
        ]
        for r in peaks:
            st = r.get("stats")
            unit = str(r.get("unit", ""))
            lines.append(
                f"| `{r.get('name', '?')}` | **{row_stat_text(r, st, 'median', 2)}** | "
                f"{row_stat_text(r, st, 'max', 2)} | `{unit}` | `{profiling_source_of(r)}` |"
            )
        lines.append(
            "\nPeak units are reported per row (`TF/s` and `TOP/s` are distinct and must never be mixed or summed). "
            "Only `profiling_source=device` rows with `n > 0` are device-measured peaks; `host_fallback` rows use "
            "host wall time, `unknown` rows are legacy/untagged, and `unavailable`/`n=0` rows have no measurement."
        )
    else:
        lines.append("_Compute peaks not measured._")
    lines.append("")

    gemm_rows = data.get("gemm_bf16_xmx") if isinstance(data.get("gemm_bf16_xmx"), list) else []
    gemm_rows = [r for r in gemm_rows if isinstance(r, dict)]
    if gemm_rows:
        lines += [
            "Unstaged memory-backed BF16 XMX GEMM baseline (`MT=2, NT=2`, lower-bound reference — not tuned Arcane kernels):",
            "",
            "| Shape (`N×K`) | M | Median latency (ms) | Median TF/s | Effective GB/s | Profiling source |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in gemm_rows:
            m_val = r.get("M") if not isinstance(r.get("M"), bool) else "-"
            lines.append(
                f"| `{r.get('shape', '?')}` | {m_val} | {row_stat_text(r, r.get('ms_stats'), 'median', 4)} | "
                f"{row_stat_text(r, r.get('tfs_stats'), 'median', 2)} | {gemm_eff_gbps_text(r)} | "
                f"`{profiling_source_of(r)}` |"
            )
        lines.append("")

    gemv_rows = data.get("gemv_m1") if isinstance(data.get("gemv_m1"), list) else []
    gemv_rows = [r for r in gemv_rows if isinstance(r, dict)]
    if gemv_rows:
        flush_sizes = sorted({int(r["flush_bytes"]) for r in gemv_rows
                              if is_int(r.get("flush_bytes")) and r["flush_bytes"] > 0})
        flush_modes = sorted({str(r["flush_mode"]) for r in gemv_rows
                              if isinstance(r.get("flush_mode"), str) and r["flush_mode"]})
        size_txt = ", ".join(human_bytes(s) for s in flush_sizes) if flush_sizes else "unrecorded"
        mode_txt = ", ".join(f"`{m}`" for m in flush_modes) if flush_modes else "`unavailable`"
        cold_note = ""
        if any(r.get("flush_mode") != "read_only_cold_dram" or not (is_int(r.get("flush_bytes")) and r["flush_bytes"] >= 32 * 1024 * 1024)
               for r in gemv_rows):
            cold_note = " Rows with `flush_mode=unavailable` or flush `< 32 MiB` did not have cold L2 eviction."
        lines += [
            f"Naive `M=1` one-thread-per-row GEMV baseline (L2 flush mode {mode_txt}, flush buffer {size_txt}):{cold_note}",
            "",
            "| Dtype | Shape (`N×K`) | Median GB/s | Median µs | Profiling source |",
            "| --- | --- | ---: | ---: | --- |",
        ]
        for r in gemv_rows:
            lines.append(
                f"| `{r.get('dtype', '?')}` | `{r.get('shape', '?')}` | "
                f"{row_stat_text(r, r.get('gbps_stats'), 'median', 1)} | "
                f"{row_stat_text(r, r.get('us_stats'), 'median', 1)} | `{profiling_source_of(r)}` |"
            )
        lines.append("")

    # 5. Launch/sync
    ls = data.get("launch_sync") if isinstance(data.get("launch_sync"), dict) else {}
    lines += ["## 5. Launch & Synchronization Overhead", ""]
    if ls and (ls.get("single_submit_wait_us") is not None or ls.get("event_wait_us") is not None
               or ls.get("barrier_submit_wait_us") is not None or ls.get("bursts")):
        lines += ["| Metric | Median | Min | P90 | Max |", "| --- | ---: | ---: | ---: | ---: |"]
        for label, key in (
            ("Single empty `submit + wait()` (µs)", "single_submit_wait_us"),
            ("`event.wait()` (µs)", "event_wait_us"),
            ("`ext_oneapi_submit_barrier().wait()` (µs)", "barrier_submit_wait_us"),
        ):
            if key in ls and ls.get(key) is not None:
                st = ls.get(key)
                lines.append(
                    f"| {label} | **{stat_text(st, 'median', 2)}** | {stat_text(st, 'min', 2)} | "
                    f"{stat_text(st, 'p90', 2)} | {stat_text(st, 'max', 2)} |"
                )
        lines.append("")
        bursts = ls.get("bursts") if isinstance(ls.get("bursts"), list) else []
        if bursts:
            lines += [
                "| Burst N | Submit µs/kernel | Wall µs/kernel | GPU kernel µs | GPU inter-kernel gap µs | Profiling source |",
                "| ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for b in bursts:
                if not isinstance(b, dict):
                    continue
                bn = b.get("n") if not isinstance(b.get("n"), bool) else "-"
                lines.append(
                    f"| {bn} | {stat_text(b.get('submit_us_per_k'), 'median', 3)} | "
                    f"{stat_text(b.get('wall_us_per_k'), 'median', 3)} | "
                    f"{row_stat_text(b, b.get('gpu_kernel_dur_us'), 'median', 3)} | "
                    f"{row_stat_text(b, b.get('gpu_inter_kernel_gap_us'), 'median', 3)} | "
                    f"`{profiling_source_of(b)}` |"
                )
            lines.append("")
    else:
        lines += ["_Launch/sync section not measured._", ""]

    # 6. PCIe
    pcie_rows = data.get("pcie_transfer") if isinstance(data.get("pcie_transfer"), list) else []
    pcie_rows = [r for r in pcie_rows if isinstance(r, dict)]
    lines += ["## 6. Host ↔ Device PCIe Transfer Bandwidth", ""]
    if pcie_rows:
        sizes_bytes = sorted({r.get("bytes") for r in pcie_rows if is_int(r.get("bytes"))})
        pref_bytes = sizes_bytes[-1] if sizes_bytes else None
        bidir_rows = [r for r in pcie_rows if r.get("dir") == "bidir"]
        bidir_at_pref = next((r for r in bidir_rows if is_int(r.get("bytes")) and r.get("bytes") == pref_bytes), None)
        bidir_any = max(bidir_rows, key=lambda r: r.get("bytes") if is_int(r.get("bytes")) else -1, default=None)
        bidir = bidir_at_pref or bidir_any
        if pref_bytes is not None:
            pinned_h2d = next((r for r in pcie_rows if r.get("mem") == "pinned" and r.get("dir") == "h2d" and r.get("bytes") == pref_bytes), None)
            pinned_d2h = next((r for r in pcie_rows if r.get("mem") == "pinned" and r.get("dir") == "d2h" and r.get("bytes") == pref_bytes), None)
            h2d_v = stat_text(pinned_h2d.get("gbps_stats")) if pinned_h2d else "unavailable"
            d2h_v = stat_text(pinned_d2h.get("gbps_stats")) if pinned_d2h else "unavailable"
            summary = f"At largest measured size `{human_bytes(pref_bytes)}`: pinned H2D **{h2d_v} GB/s**, pinned D2H **{d2h_v} GB/s**"
            if bidir is not None:
                bidir_v = stat_text(bidir.get("gbps_stats"))
                bidir_b = bidir.get("bytes")
                if bidir_at_pref is not None:
                    summary += f", pinned bidirectional aggregate **{bidir_v} GB/s**."
                else:
                    summary += f"; pinned bidirectional aggregate **{bidir_v} GB/s** (measured at `{human_bytes(bidir_b)}`)."
            else:
                summary += "."
            lines.append(summary)
            lines.append("")
        elif bidir is not None:
            lines.append(f"Pinned bidirectional aggregate: **{stat_text(bidir.get('gbps_stats'))} GB/s** (measured at `{human_bytes(bidir.get('bytes'))}`).")
            lines.append("")
        lines += [
            "| Host memory | Direction | Size | Median GB/s | Min GB/s | Max GB/s | Median host µs |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        dir_order = {"h2d": 0, "d2h": 1, "bidir": 2}
        mem_order = {"pinned": 0, "pageable": 1}
        for r in sorted(pcie_rows, key=lambda x: (x.get("bytes", 0) if is_int(x.get("bytes")) else 0,
                                                mem_order.get(str(x.get("mem")), 9),
                                                dir_order.get(str(x.get("dir")), 9))):
            st = r.get("gbps_stats")
            lines.append(
                f"| `{r.get('mem', '?')}` | `{r.get('dir', '?')}` | {human_bytes(r.get('bytes'))} | "
                f"**{stat_text(st, 'median', 3)}** | {stat_text(st, 'min', 3)} | {stat_text(st, 'max', 3)} | "
                f"{stat_text(r.get('host_us_stats'), 'median', 2)} |"
            )
        lines.append("")
        lines.append(
            "PCIe notes: pinned H2D/D2H figures use page-locked SYCL USM host memory; pageable D2H is typically much slower "
            "than pinned. Bidirectional aggregates sum H2D + D2H bytes on two queues — full-duplex overlap does not imply 2× link rate."
        )
    else:
        lines.append("_PCIe transfer section not measured._")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Input calibration JSON (xe-calib.v1 or b70-hw-calibration.v1)")
    ap.add_argument("--output", required=True, help="Output Markdown path")
    ap.add_argument("--title", default=None, help="Optional H1 report title")
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("Input JSON must be an object")
    md = render(data, args.title)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out} ({len(md)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
