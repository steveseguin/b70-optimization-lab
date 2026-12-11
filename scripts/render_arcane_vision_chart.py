#!/usr/bin/env python3
"""Render the 300-DPI Arcane Wave-16N Multimodal Vision Benchmark Chart.

Reads a receipt JSON produced by `arcane/benchmarks/bench_vision.py` (or a direct
chart spec JSON) and renders a publication-quality two-panel 300-DPI PNG chart
matching `scripts/render_arcane_v16_chart.py`:
  - Panel 1: ViT Image Encode and Parallel Turn Throughput on Intel Arc Pro B70
             (Pre-16N Scalar SIMT vs Wave-16N Xe2 XMX DPAS + SLM FA2 + Zero-PCIe,
             across 512x512, 1024x1024, and 1920x1080 Browser UI for Qwen3.5-4B,
             Inkling-2-Mini, and Qwen3.8-27B, plus 2x Replica parallel img/s)
  - Panel 2: End-to-End Multimodal Turn Speed & OCR / 1080p Browser-UI Quality
             (Qwen3.5-4B, Inkling-2-Mini + DFlash-2, Qwen3.8-27B + MTP,
             and Qwen4-35B-A3B + Qwen3.5-4B Vision Helper)

Usage:
  /tmp/arcane-mpl-venv/bin/python scripts/render_arcane_vision_chart.py \
      --input /tmp/arcane_vision_bench.json --output /tmp/arcane_vision_chart.png
  /tmp/arcane-mpl-venv/bin/python scripts/render_arcane_vision_chart.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import zlib
from typing import Any

DEFAULT_TITLE = "Intel Arc Pro B70 · Arcane v1.6 Multimodal Vision & Video"
DEFAULT_SUBTITLE = "Xe2 Zero-SLM Pre-Packed ViT FA2 + 16×32 DPAS + GPU Preproc + Conv3D Video · 512×512 / 1024×1024 / 1920×1080 Browser UI"
SELF_TEST_OUT = Path("/tmp/test_vision_chart.png")
DEFAULT_MPL_VENV = Path("/tmp/arcane-mpl-venv/bin/python")

INK = "#1a1a1a"
MUTED = "#555555"
GRID = "#e3e3e3"
RULE = "#d0d0d0"
FONT_STACK = ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]

COLOR_SIMT = "#94a3b8"
COLOR_XMX = "#1f77b4"
COLOR_PARALLEL = "#2ca02c"
COLOR_TURN = "#1f77b4"
COLOR_HELPER = "#ff7f0e"

RES_ORDER = (
    ("ocr_512", "512×512 OCR"),
    ("table_1024", "1024×1024 Table"),
    ("browser_1080p", "1920×1080 Browser UI"),
)


class ReceiptError(ValueError):
    pass


# --------------------------------------------------------------------------- spec normalization

def _finite_nonneg(val: Any, where: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ReceiptError(f"{where}: expected number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ReceiptError(f"{where}: must be finite and >= 0, got {val!r}")
    return f


def _normalize_chart_spec(raw: dict[str, Any]) -> dict[str, Any]:
    """Accept either a bench_vision.py receipt or a direct chart spec."""
    if not isinstance(raw, dict):
        raise ReceiptError("top-level JSON must be an object")

    if "panel1" in raw and "panel2" in raw:
        spec = dict(raw)
    elif raw.get("schema_version", "").startswith("arcane-vision-bench") or "runs" in raw:
        spec = receipt_to_chart_spec(raw)
    else:
        raise ReceiptError("input JSON must contain 'panel1'/'panel2' or bench_vision 'runs'")

    for pkey in ("panel1", "panel2"):
        p = spec.get(pkey)
        if not isinstance(p, dict) or not isinstance(p.get("sections"), list) or not p["sections"]:
            raise ReceiptError(f"{pkey}: must have a non-empty 'sections' list")
        for si, sec in enumerate(p["sections"]):
            if not isinstance(sec, dict) or not sec.get("title") or not isinstance(sec.get("rows"), list) or not sec["rows"]:
                raise ReceiptError(f"{pkey}.sections[{si}]: requires 'title' and non-empty 'rows'")
            for ri, row in enumerate(sec["rows"]):
                if not isinstance(row, dict) or not row.get("label"):
                    raise ReceiptError(f"{pkey}.sections[{si}].rows[{ri}]: requires 'label'")
    return spec


def _match_model_group(label: str) -> str | None:
    low = label.lower()
    if "helper" in low:
        return "2× Qwen4-35B-A3B + Qwen3.5-4B Helper"
    if "qwen4" in low:
        if "2×" in low or "2x" in low:
            return "2× Qwen4-35B-A3B XeBit4 + DFlash-2"
        if "1×" in low or "1x" in low:
            return "1× Qwen4-35B-A3B UD-Q4_K_XL + DFlash-2"
        return "Qwen4-35B-A3B + DFlash-2"
    if "ornith" in low:
        return "2× Ornith-1.5-35B-A3B + MTP" if "2×" in low or "2x" in low else "Ornith-1.5-35B-A3B + MTP"
    if "lfm2" in low or "lfm3" in low:
        if "q2_k" in low or "q2k" in low:
            return "LFM2-VL-1.6B (Q2_K 462 MiB)"
        if "q8_0" in low or "q8" in low:
            return "LFM2-VL-1.6B (Q8_0)"
        return "LFM2-VL-1.6B"
    if "3.5-4b" in low or "3.5 4b" in low:
        return "Qwen3.5-4B"
    if "inkling" in low:
        return "Inkling-2-Mini + DFlash-2"
    if "3.8-27b" in low or "27b" in low:
        return "Qwen3.8-27B + MTP"
    if "gemma" in low:
        return "Gemma-4-12B"
    return None


def receipt_to_chart_spec(receipt: dict[str, Any]) -> dict[str, Any]:
    """Convert a `bench_vision.py` JSON receipt into the two-panel chart spec."""
    runs = receipt.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ReceiptError("bench_vision receipt has no 'runs' entries")

    # Group runs for Panel 1 by model group & resolution.
    p1_data: dict[tuple[str, str], dict[str, Any]] = {}
    par_rows: list[dict[str, Any]] = []
    p2_groups: dict[str, list[dict[str, Any]]] = {}

    for r in runs:
        if not isinstance(r, dict):
            continue
        label = str(r.get("model_label") or "Model")
        group = _match_model_group(label) or label
        res_id = str(r.get("resolution_id") or "")
        variant = str(r.get("variant") or "xmx").lower()

        p2_groups.setdefault(group, []).append(r)

        if r.get("parallel_img_per_s") is not None and res_id:
            res_lbl = dict(RES_ORDER).get(res_id, res_id)
            par_rows.append({
                "label": f"{group} · {res_lbl}",
                "xmx": _finite_nonneg(r.get("parallel_img_per_s"), "parallel_img_per_s"),
                "simt": None,
                "parallel": True,
                "note": f"{r['parallel_img_per_s']:.1f} full turns/s (2× replicas)",
            })

        if res_id and "helper" not in group.lower():
            img_s = _finite_nonneg(r.get("encode_img_per_s"), "encode_img_per_s")
            cold_ms = _finite_nonneg(r.get("encode_cold_ms"), "encode_cold_ms")
            ttft_ms = _finite_nonneg(r.get("prefill_ttft_ms"), "prefill_ttft_ms")
            seq4 = _finite_nonneg(r.get("seq4_img_per_s"), "seq4_img_per_s")
            if img_s is not None:
                cell = p1_data.setdefault((group, res_id), {"label": res_id})
                if variant == "simt":
                    cell["simt"] = img_s
                    cell["simt_ms"] = cold_ms
                    cell["simt_ttft_ms"] = ttft_ms
                elif variant == "xmx":
                    cell["xmx"] = img_s
                    cell["xmx_ms"] = cold_ms
                    cell["xmx_ttft_ms"] = ttft_ms
                    cell["seq4"] = seq4

    p1_sections: list[dict[str, Any]] = []
    preferred_p1 = (
        "2× Qwen4-35B-A3B XeBit4 + DFlash-2",
        "1× Qwen4-35B-A3B UD-Q4_K_XL + DFlash-2",
        "Qwen4-35B-A3B + DFlash-2",
        "2× Ornith-1.5-35B-A3B + MTP",
        "Ornith-1.5-35B-A3B + MTP",
        "Inkling-2-Mini + DFlash-2",
        "LFM2-VL-1.6B (Q8_0)",
        "LFM2-VL-1.6B (Q2_K 462 MiB)",
        "LFM2-VL-1.6B",
        "Qwen3.5-4B",
        "Qwen3.8-27B + MTP",
        "Gemma-4-12B",
    )
    seen_groups = [g for g in preferred_p1 if any(k[0] == g for k in p1_data)]
    for k_group, _ in p1_data:
        if k_group not in seen_groups:
            seen_groups.append(k_group)

    for grp in seen_groups:
        rows = []
        for res_id, res_label in RES_ORDER:
            item = p1_data.get((grp, res_id))
            if not item:
                continue
            xmx_v = item.get("xmx")
            simt_v = item.get("simt")
            speedup = (item["simt_ms"] / item["xmx_ms"]) if (item.get("simt_ms") and item.get("xmx_ms") and item["xmx_ms"] > 0) else (
                (xmx_v / simt_v) if (xmx_v and simt_v and simt_v > 0) else None
            )
            ms_str = f" ({item['xmx_ms']:.0f} ms)" if item.get("xmx_ms") is not None else ""
            sp_str = f" · {speedup:.1f}×" if speedup is not None else ""
            seq_str = f" · burst {item['seq4']:.1f} img/s" if (item.get("seq4") and xmx_v and item["seq4"] > xmx_v * 1.15) else ""
            note = f"{xmx_v:.1f} img/s{ms_str}{sp_str}{seq_str}" if xmx_v is not None else ""
            rows.append({
                "label": res_label,
                "simt": simt_v,
                "xmx": xmx_v,
                "note": note,
            })
        if rows:
            p1_sections.append({"title": grp, "rows": rows})

    if par_rows:
        p1_sections.append({"title": "2× Replica Parallel HTTP Turn Throughput", "rows": par_rows})
    if not p1_sections:
        p1_sections = [{"title": "Vision Throughput", "rows": [{"label": "No ViT pipe runs", "simt": None, "xmx": None, "note": "not measured"}]}]

    # Panel 2: End-to-End Multimodal Decode Speed & Helper Latency
    p2_rows: list[dict[str, Any]] = []
    for grp, grp_runs in p2_groups.items():
        is_helper = "helper" in grp.lower()
        xmx_pipe = [r for r in grp_runs if str(r.get("variant", "")).lower() == "xmx" and r.get("encode_cold_ms") is not None]
        cand = xmx_pipe or [r for r in grp_runs if str(r.get("variant", "")).lower() != "simt"] or grp_runs
        tok_vals = [float(r["decode_tok_s"]) for r in cand if r.get("decode_tok_s") is not None and float(r["decode_tok_s"]) > 0]
        if any(r.get("cold_image_turn_wall_ms") is not None for r in cand):
            turn_key, turn_label = "cold_image_turn_wall_ms", "mean cold pipe wall"
        elif any(r.get("encode_cold_ms") is not None for r in cand):
            turn_key, turn_label = "total_turn_ms", "mean stage sum"
        else:
            turn_key, turn_label = "total_turn_ms", "mean HTTP turn"
        turn_vals = [float(r[turn_key]) for r in cand if r.get(turn_key) is not None]
        ocr_512_vals = [float(r["ocr_recall"]) for r in grp_runs
                        if r.get("resolution_id") == "ocr_512" and r.get("ocr_recall") is not None]
        warm_helper_vals = [float(r["helper_warm_ms"]) for r in grp_runs if r.get("helper_warm_ms") is not None]
        cold_helper_vals = [float(r["helper_cold_ms"]) for r in grp_runs if r.get("helper_cold_ms") is not None]
        helper_sp_vals = [float(r["helper_cache_speedup"]) for r in grp_runs if r.get("helper_cache_speedup") is not None]

        if is_helper and warm_helper_vals:
            warm_ms = sum(warm_helper_vals) / len(warm_helper_vals)
            cold_ms = sum(cold_helper_vals) / len(cold_helper_vals) if cold_helper_vals else None
            sp = sum(helper_sp_vals) / len(helper_sp_vals) if helper_sp_vals else None
            # Effective warm follow-up tok/s (64 output tokens / warm HTTP turn s)
            tok_s = round(64.0 / (warm_ms / 1000.0), 1) if warm_ms > 0 else None
            parts = []
            if tok_s is not None:
                parts.append(f"{tok_s:.1f} tok/s warm")
            parts.append(f"{warm_ms:.0f} ms cached follow-up")
            if cold_ms is not None and sp is not None:
                parts.append(f"{cold_ms:.0f} ms cold ({sp:.1f}× cache speedup)")
            if ocr_512_vals:
                parts.append(f"512px OCR {round(100.0 * sum(ocr_512_vals) / len(ocr_512_vals))}%")
        else:
            tok_s = round(sum(tok_vals) / len(tok_vals), 1) if tok_vals else None
            turn_ms = round(sum(turn_vals) / len(turn_vals), 1) if turn_vals else None
            ocr_pct = round(100.0 * sum(ocr_512_vals) / len(ocr_512_vals)) if ocr_512_vals else None
            parts = []
            if tok_s is not None:
                parts.append(f"{tok_s:.1f} tok/s decode")
            if turn_ms is not None:
                parts.append(f"{turn_ms:.0f} ms {turn_label}")
            if ocr_pct is not None:
                parts.append(f"512px OCR {ocr_pct}%")
        p2_rows.append({
            "label": grp,
            "value": tok_s,
            "is_helper": is_helper,
            "note": " · ".join(parts) if parts else "not yet measured",
        })
    p2_rows.sort(key=lambda r: (r["value"] is None, -(r["value"] or 0.0)))

    return {
        "title": receipt.get("title") or DEFAULT_TITLE,
        "subtitle": receipt.get("subtitle") or DEFAULT_SUBTITLE,
        "footnote": receipt.get("footnote") or f"Source: {receipt.get('schema_version', 'bench_vision')} ({receipt.get('host', 'local')})",
        "watermark": receipt.get("watermark") or "",
        "panel1": {
            "title": "Panel 1 · ViT Encode (img/s) and Parallel Turns (turns/s)",
            "xlabel": "Rate per second (see row units)",
            "series": [
                {"key": "simt", "label": "Pre-16N Scalar SIMT", "color": COLOR_SIMT},
                {"key": "xmx", "label": "Wave-16S Xe2 Zero-SLM FA2 + 16×32 DPAS + GPU Preproc", "color": COLOR_XMX},
            ],
            "sections": p1_sections,
        },
        "panel2": {
            "title": "Panel 2 · End-to-End Multimodal Turn Speed & OCR / 1080p Browser-UI Quality",
            "xlabel": "decode tokens / second (higher is better; turn latency & OCR / UI accuracy annotated)",
            "series": [
                {"key": "native", "label": "Native --vision Engine", "color": COLOR_TURN},
                {"key": "helper", "label": "Text Flagship + --vision-helper", "color": COLOR_HELPER},
            ],
            "sections": [{"title": "End-to-End Multimodal Models", "rows": p2_rows}],
        },
    }


# --------------------------------------------------------------------------- matplotlib import & render

def _import_matplotlib():
    try:
        import matplotlib
    except ImportError:
        alt = os.environ.get("ARCANE_CHART_PYTHON") or (str(DEFAULT_MPL_VENV) if DEFAULT_MPL_VENV.exists() else "")
        if alt and os.path.abspath(alt) != os.path.abspath(sys.executable) and not os.environ.get("_ARCANE_CHART_REEXEC"):
            os.environ["_ARCANE_CHART_REEXEC"] = "1"
            os.execv(alt, [alt, os.path.abspath(__file__), *sys.argv[1:]])
        sys.exit(
            "error: matplotlib is not installed for " + sys.executable +
            "\n  run with /tmp/arcane-mpl-venv/bin/python or set ARCANE_CHART_PYTHON."
        )
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import transforms
    return matplotlib, plt, transforms


def _layout_panel1(panel: dict[str, Any]):
    ypos, labels, headers, bars = [], [], [], []
    y = 0.0
    bar_h = 0.36
    for sec in panel["sections"]:
        headers.append((y, sec["title"]))
        y += 1.05
        for row in sec["rows"]:
            ypos.append(y)
            labels.append(row["label"])
            simt = row.get("simt")
            xmx = row.get("xmx")
            is_par = bool(row.get("parallel"))
            note = row.get("note") or ""
            present = []
            if simt is not None:
                present.append(("simt", float(simt), COLOR_SIMT))
            if xmx is not None:
                present.append(("xmx", float(xmx), COLOR_PARALLEL if is_par else COLOR_XMX))
            n = len(present)
            if n == 0:
                bars.append((y, None, None, "not yet measured", True))
            else:
                for j, (_, v, col) in enumerate(present):
                    off = (j - (n - 1) / 2.0) * bar_h
                    label_txt = note if (j == n - 1 and note) else f"{v:.1f}"
                    bars.append((y + off, v, col, label_txt, j == n - 1))
            y += 1.0
        y += 0.30
    return ypos, labels, headers, bars, y


def _layout_panel2(panel: dict[str, Any]):
    ypos, labels, headers, bars = [], [], [], []
    y = 0.0
    bar_h = 0.54
    for sec in panel["sections"]:
        headers.append((y, sec["title"]))
        y += 1.0
        for row in sec["rows"]:
            ypos.append(y)
            labels.append(row["label"])
            val = row.get("value")
            col = COLOR_HELPER if row.get("is_helper") else COLOR_TURN
            note = row.get("note") or ""
            if val is None:
                bars.append((y, None, None, note or "not yet measured", True))
            else:
                bars.append((y, float(val), col, note or f"{float(val):.1f}", True))
            y += 1.0
        y += 0.25
    return ypos, labels, headers, bars, y


def _draw_panel(fig, ax, transforms, panel: dict[str, Any], layout_fn) -> None:
    ypos, labels, headers, bars, total = layout_fn(panel)
    vals = [b[1] for b in bars if b[1] is not None]
    vmax = max(vals) if vals else 1.0
    bar_h = 0.32 if layout_fn is _layout_panel1 else 0.52

    for yy, v, color, txt, bold_txt in bars:
        if v is None:
            ax.text(vmax * 0.015, yy, txt, va="center", ha="left", fontsize=9, color=MUTED, style="italic")
            continue
        ax.barh(yy, v, height=bar_h, color=color, edgecolor="none", zorder=3)
        ax.text(
            v + vmax * 0.012,
            yy,
            txt,
            va="center",
            ha="left",
            fontsize=8.5,
            color=INK if bold_txt else MUTED,
            fontweight="bold" if bold_txt else "normal",
            zorder=4,
        )

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(total - 0.15, -0.75)
    xlim_mult = 1.48 if layout_fn is _layout_panel1 else 2.65
    ax.set_xlim(0, vmax * xlim_mult)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.8, length=0)
    ax.set_xlabel(panel["xlabel"], fontsize=9.2, labelpad=6)

    trans = transforms.blended_transform_factory(fig.transFigure, ax.transData)
    ax.text(0.03, -1.02, panel["title"], transform=trans, fontsize=11.5, fontweight="bold",
            color=INK, va="bottom", ha="left", clip_on=False)
    for yy, title in headers:
        ax.text(0.03, yy + 0.18, title, transform=trans, fontsize=10.5, fontweight="bold", color=INK, va="center", ha="left")
        ax.plot([0.03, 0.96], [yy + 0.52, yy + 0.52], transform=trans, color=RULE, linewidth=0.8, clip_on=False)


def render(spec: dict[str, Any], out: Path, dpi: int = 300) -> Path:
    _, plt, transforms = _import_matplotlib()
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "axes.edgecolor": "#bbbbbb",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
    })

    _, _, _, _, total1 = _layout_panel1(spec["panel1"])
    _, _, _, _, total2 = _layout_panel2(spec["panel2"])
    height = 3.15 + 0.36 * (total1 + total2)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.8, height),
        gridspec_kw={"height_ratios": [max(total1, 2.0), max(total2, 2.0)], "hspace": 0.32},
    )
    top = 1.0 - 1.88 / height
    bottom = 0.85 / height if spec.get("footnote") else 0.48 / height
    fig.subplots_adjust(left=0.295, right=0.96, top=top, bottom=bottom)

    _draw_panel(fig, ax1, transforms, spec["panel1"], _layout_panel1)
    _draw_panel(fig, ax2, transforms, spec["panel2"], _layout_panel2)

    fig.text(0.03, 1.0 - 0.36 / height, spec["title"], fontsize=18.5, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.03, 1.0 - 0.72 / height, spec["subtitle"], fontsize=10.8, color=MUTED, ha="left", va="center")

    legend_handles = [
        Patch(facecolor=COLOR_SIMT, label="Pre-16N Scalar SIMT"),
        Patch(facecolor=COLOR_XMX, label="Wave-16S Xe2 Zero-SLM FA2 + 16×32 DPAS + GPU Preproc"),
        Patch(facecolor=COLOR_PARALLEL, label="2× Replica Parallel"),
        Patch(facecolor=COLOR_HELPER, label="Text Flagship + --vision-helper"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.025, 1.0 - 1.08 / height),
        ncol=4,
        frameon=False,
        fontsize=8.8,
        handlelength=1.2,
        columnspacing=1.3,
    )

    if spec.get("footnote"):
        fig.text(0.03, 0.25 / height, spec["footnote"], fontsize=8.0, color=MUTED, ha="left", va="center")
    if spec.get("watermark"):
        fig.text(0.55, 0.50, spec["watermark"], fontsize=28, color="#cc0000", alpha=0.16,
                 ha="center", va="center", rotation=18, fontweight="bold")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- PNG check

def check_png(path: Path, min_dpi: int | None = None) -> tuple[int, int]:
    """Validate PNG signature, IHDR, CRCs, pHYs DPI, IEND, and Pillow pixel decode."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, w, h, seen_iend, phys = 8, 0, 0, False, None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        if zlib.crc32(ctype + body) & 0xFFFFFFFF != crc:
            raise ValueError(f"{path}: bad CRC in {ctype!r}")
        if ctype == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif ctype == b"pHYs":
            ppm_x, _, unit = struct.unpack(">IIB", body)
            phys = ppm_x * 0.0254 if unit == 1 else None
        elif ctype == b"IEND":
            seen_iend = True
            break
        pos += 12 + length
    if not seen_iend or w <= 0 or h <= 0:
        raise ValueError(f"{path}: truncated or empty PNG")
    if min_dpi and (phys is None or round(phys) < min_dpi):
        raise ValueError(f"{path}: DPI {phys} < {min_dpi}")
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.load()
            if im.size != (w, h):
                raise ValueError(f"{path}: Pillow size {im.size} != IHDR {(w, h)}")
    except ImportError:
        pass
    return w, h


# --------------------------------------------------------------------------- self-test

def self_test_spec() -> dict[str, Any]:
    """Synthetic layout fixture exercising both panels (NOT real GPU measurements)."""
    return {
        "title": DEFAULT_TITLE,
        "subtitle": DEFAULT_SUBTITLE,
        "footnote": "SELF-TEST: synthetic layout values, not real B70 GPU measurements. Do not publish.",
        "watermark": "SELF-TEST · NOT DATA",
        "panel1": {
            "title": "Panel 1 · ViT Encode (img/s) and Parallel Turns (turns/s)",
            "xlabel": "Rate per second (see row units)",
            "sections": [
                {
                    "title": "Qwen3.5-4B (Fast OCR / UI Helper)",
                    "rows": [
                        {"label": "512×512 OCR", "simt": 22.0, "xmx": 95.0, "note": "95.0 img/s (10.5 ms) · 4.3×"},
                        {"label": "1024×1024 Table", "simt": 11.5, "xmx": 48.0, "note": "48.0 img/s (20.8 ms) · 4.2×"},
                        {"label": "1920×1080 Browser UI", "simt": 5.2, "xmx": 24.5, "note": "24.5 img/s (40.8 ms) · 4.7×"},
                    ],
                },
                {
                    "title": "Inkling-2-Mini",
                    "rows": [
                        {"label": "512×512 OCR", "simt": 18.0, "xmx": 74.0, "note": "74.0 img/s (13.5 ms) · 4.1×"},
                        {"label": "1024×1024 Table", "simt": 9.8, "xmx": 39.0, "note": "39.0 img/s (25.6 ms) · 4.0×"},
                        {"label": "1920×1080 Browser UI", "simt": 4.4, "xmx": 19.2, "note": "19.2 img/s (52.1 ms) · 4.4×"},
                    ],
                },
                {
                    "title": "Qwen3.8-27B",
                    "rows": [
                        {"label": "512×512 OCR", "simt": 14.0, "xmx": 56.0, "note": "56.0 img/s (17.9 ms) · 4.0×"},
                        {"label": "1024×1024 Table", "simt": 7.5, "xmx": 31.0, "note": "31.0 img/s (32.3 ms) · 4.1×"},
                        {"label": "1920×1080 Browser UI", "simt": 3.5, "xmx": 15.8, "note": "15.8 img/s (63.3 ms) · 4.5×"},
                    ],
                },
                {
                    "title": "2× Replica Parallel Throughput",
                    "rows": [
                        {"label": "Qwen3.5-4B · 1080p 2× Replica", "simt": 24.5, "xmx": 47.6, "parallel": True,
                         "note": "47.6 turns/s (1.94× scaling)"},
                    ],
                },
            ],
        },
        "panel2": {
            "title": "Panel 2 · End-to-End Multimodal Turn Speed & OCR / 1080p Browser-UI Quality",
            "xlabel": "decode tokens / second (higher is better; turn time & OCR / UI quality annotated)",
            "sections": [
                {
                    "title": "End-to-End Multimodal Models",
                    "rows": [
                        {"label": "Qwen3.5-4B (Fast OCR Helper)", "value": 107.4, "is_helper": False,
                         "note": "107.4 tok/s · 245 ms turn · OCR 100% · 1080p UI 96%"},
                        {"label": "Inkling-2-Mini + DFlash-2", "value": 212.0, "is_helper": False,
                         "note": "212.0 tok/s · 195 ms turn · OCR 98% · 1080p UI 94%"},
                        {"label": "Qwen3.8-27B + MTP", "value": 64.5, "is_helper": False,
                         "note": "64.5 tok/s · 420 ms turn · OCR 100% · 1080p UI 98%"},
                        {"label": "Qwen4-35B-A3B + Qwen3.5-4B Helper", "value": 473.4, "is_helper": True,
                         "note": "473.4 tok/s · 310/140 ms · OCR 100% · UI 96%"},
                    ],
                },
            ],
        },
    }


def run_self_test(dpi: int) -> int:
    spec = _normalize_chart_spec(self_test_spec())
    for bad in ({}, {"runs": []}, {"panel1": {"sections": []}, "panel2": {"sections": []}}):
        try:
            _normalize_chart_spec(bad)
        except ReceiptError:
            continue
        print(f"FAIL: accepted invalid input {bad}", file=sys.stderr)
        return 1
    out = render(spec, SELF_TEST_OUT, dpi=dpi)
    w, h = check_png(out, min_dpi=dpi)
    print(f"ok  {out}  {w}x{h}px  {out.stat().st_size} bytes  {dpi} dpi")
    print("self-test PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, help="bench_vision.py receipt JSON or chart spec JSON")
    ap.add_argument("--output", type=Path, help="output 300-DPI PNG path")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--self-test", action="store_true", help=f"render synthetic sample chart to {SELF_TEST_OUT}")
    args = ap.parse_args(argv)
    if args.dpi <= 0:
        print(f"error: --dpi must be > 0, got {args.dpi}", file=sys.stderr)
        return 2
    if args.self_test:
        return run_self_test(args.dpi)
    if not args.input or not args.output:
        ap.error("--input and --output are required (or use --self-test)")
    if args.output.suffix.lower() != ".png":
        print(f"error: --output must end with .png, got {args.output}", file=sys.stderr)
        return 2
    try:
        raw = json.loads(args.input.read_text(encoding="utf-8"))
        spec = _normalize_chart_spec(raw)
        out = render(spec, args.output, dpi=args.dpi)
        w, h = check_png(out, min_dpi=args.dpi)
        print(f"wrote {out}  {w}x{h}px  {args.dpi} dpi")
    except (ReceiptError, json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"error: {args.input}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
