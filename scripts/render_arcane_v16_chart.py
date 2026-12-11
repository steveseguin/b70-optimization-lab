#!/usr/bin/env python3
"""Render the Arcane v1.6-universal decode chart from a receipts JSON file.

Every number on the chart comes from the input file; nothing is hard-coded.
Style follows the v1.1/v1.2 release charts (docs/assets/arcane-v1.*-b70-*.png):
bold "Intel Arc Pro B70" header, one subtitle line, grouped horizontal bars
(blue = Lossless KV16, orange = Balanced KV8, green = Speed), inline values,
sans-serif type and a footnote.

Usage:
  render_arcane_v16_chart.py --input receipts.json --output chart.png [--dpi 300] [--split]
  render_arcane_v16_chart.py --self-test        # synthetic data -> /tmp/test_v16_chart.png

--split also writes one companion PNG per section (<output stem>-<section slug>.png).

Input schema (values are tok/s; a value may be a number, null/absent for
"not measured", or {"tps": <number>, "receipt": "<path or id>"}):

{
  "title": "Intel Arc Pro B70",                                   # optional
  "subtitle": "Arcane v1.6 · Universal Xe2 Engine · Single-user decode (tok/s)",  # optional
  "footnote": "LocalMaxxing realistic suite, 4K ctx, ...",        # optional
  "series": [                                                      # optional, defaults below
    {"key": "lossless", "label": "Lossless (KV16)", "color": "#1f77b4"},
    {"key": "balanced", "label": "Balanced (KV8)",  "color": "#ff7f0e"},
    {"key": "speed",    "label": "Speed",           "color": "#2ca02c"}
  ],
  "sections": [
    {"title": "Qwen4-35B-A3B + DFlash-2",
     "rows": [{"label": "1× XeBit4", "values": {"lossless": 435.4, "balanced": null,
                                                 "speed": {"tps": 470.0, "receipt": "data/x.json"}}}]}
  ]
}

matplotlib is required. If the running interpreter lacks it, the script
re-executes itself under $ARCANE_CHART_PYTHON when that is set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import zlib
from pathlib import Path

DEFAULT_TITLE = "Intel Arc Pro B70"
DEFAULT_SUBTITLE = "Arcane v1.6 · Universal Xe2 Engine · Single-user decode (tok/s)"
DEFAULT_SERIES = [
    {"key": "lossless", "label": "Lossless (KV16)", "color": "#1f77b4"},
    {"key": "balanced", "label": "Balanced (KV8)", "color": "#ff7f0e"},
    {"key": "speed", "label": "Speed", "color": "#2ca02c"},
]
SELF_TEST_OUT = Path("/tmp/test_v16_chart.png")

INK = "#1a1a1a"
MUTED = "#555555"
GRID = "#e3e3e3"
FONT_STACK = ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"]


# --------------------------------------------------------------------------- data

class ReceiptError(ValueError):
    pass


def _value(raw, where: str):
    """Return (tps or None, receipt or None)."""
    if raw is None:
        return None, None
    receipt = None
    if isinstance(raw, dict):
        extra = set(raw) - {"tps", "receipt"}
        if extra:
            raise ReceiptError(f"{where}: unexpected keys {sorted(extra)}")
        receipt = raw.get("receipt")
        raw = raw.get("tps")
        if raw is None:
            return None, receipt
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ReceiptError(f"{where}: tok/s must be a number, got {raw!r}")
    v = float(raw)
    if not math.isfinite(v) or v < 0:
        raise ReceiptError(f"{where}: tok/s must be finite and >= 0, got {raw!r}")
    return v, receipt


def load_spec(spec: dict) -> dict:
    """Validate and normalise a receipts spec. Raises ReceiptError on bad input."""
    if not isinstance(spec, dict):
        raise ReceiptError("top level must be a JSON object")
    series = spec.get("series") if "series" in spec and spec.get("series") is not None else DEFAULT_SERIES
    if not isinstance(series, list) or not series or not all(isinstance(s, dict) for s in series):
        raise ReceiptError("'series' must be a non-empty list of objects")
    keys = [s.get("key") for s in series]
    if any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
        raise ReceiptError("series keys must be non-empty unique strings")
    for s in series:
        if not isinstance(s.get("label"), str) or not s["label"].strip():
            raise ReceiptError(f"series {s.get('key')}: label must be a non-empty string")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(s.get("color", ""))):
            raise ReceiptError(f"series {s.get('key')}: color must be #rrggbb")
    sections = spec.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ReceiptError("'sections' must be a non-empty list")
    out_sections = []
    for si, sec in enumerate(sections):
        if not isinstance(sec, dict):
            raise ReceiptError(f"sections[{si}] must be an object")
        title = sec.get("title")
        rows = sec.get("rows")
        if not isinstance(title, str) or not title or not isinstance(rows, list) or not rows:
            raise ReceiptError(f"sections[{si}] needs a title and a non-empty rows list")
        out_rows = []
        for ri, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ReceiptError(f"sections[{si}].rows[{ri}] must be an object")
            label = row.get("label")
            if not isinstance(label, str) or not label:
                raise ReceiptError(f"sections[{si}].rows[{ri}] needs a label")
            vals = row.get("values") if row.get("values") is not None else {}
            if not isinstance(vals, dict):
                raise ReceiptError(f"{title} / {label}: values must be an object")
            unknown = set(vals) - set(keys)
            if unknown:
                raise ReceiptError(f"{title} / {label}: unknown series {sorted(unknown)}")
            parsed = {k: _value(vals.get(k), f"{title} / {label} / {k}") for k in keys}
            out_rows.append({"label": label, "values": {k: v[0] for k, v in parsed.items()},
                             "receipts": {k: v[1] for k, v in parsed.items() if v[1]}})
        out_sections.append({"title": title, "rows": out_rows})
    return {
        "title": spec.get("title") or DEFAULT_TITLE,
        "subtitle": spec.get("subtitle") or DEFAULT_SUBTITLE,
        "footnote": spec.get("footnote") or "",
        "watermark": spec.get("watermark") or "",
        "series": series,
        "sections": out_sections,
    }


# --------------------------------------------------------------------------- render

def _import_matplotlib():
    try:
        import matplotlib
    except ImportError:
        alt = os.environ.get("ARCANE_CHART_PYTHON")
        if alt and os.path.abspath(alt) != os.path.abspath(sys.executable) and not os.environ.get("_ARCANE_CHART_REEXEC"):
            os.environ["_ARCANE_CHART_REEXEC"] = "1"
            os.execv(alt, [alt, os.path.abspath(__file__), *sys.argv[1:]])
        sys.exit("error: matplotlib is not installed for " + sys.executable +
                 "\n  install it in a venv (python3 -m venv --system-site-packages V && V/bin/pip install matplotlib)"
                 "\n  and set ARCANE_CHART_PYTHON=V/bin/python, or run the script with that interpreter.")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import transforms
    return matplotlib, plt, transforms


def render(spec: dict, out: Path, dpi: int = 300) -> Path:
    matplotlib, plt, transforms = _import_matplotlib()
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
    series = spec["series"]
    nser = len(series)
    bar_h = 0.78 / nser

    # Layout: each row takes 1 unit; each section header takes 1.1 units.
    ypos, labels, headers, bars = [], [], [], []
    y = 0.0
    for sec in spec["sections"]:
        headers.append((y, sec["title"]))
        y += 1.1
        for row in sec["rows"]:
            ypos.append(y)
            labels.append(row["label"])
            present = [(i, s, row["values"][s["key"]]) for i, s in enumerate(series)
                       if row["values"][s["key"]] is not None]
            # centre the bars that exist so a row with one value is not lopsided
            n = len(present)
            for j, (i, s, v) in enumerate(present):
                off = (j - (n - 1) / 2) * bar_h
                bars.append((y + off, v, s["color"]))
            if n == 0:
                bars.append((y, None, None))
            y += 1.0
        y += 0.35
    total = y

    vmax = max([b[1] for b in bars if b[1] is not None] or [1.0])
    height = 2.05 + 0.42 * total
    fig, ax = plt.subplots(figsize=(10.5, height))
    top = 1 - 1.42 / height
    bottom = 0.92 / height if spec["footnote"] else 0.45 / height
    fig.subplots_adjust(left=0.305, right=0.955, top=top, bottom=bottom)

    for yy, v, color in bars:
        if v is None:
            ax.text(vmax * 0.01, yy, "not yet measured", va="center", ha="left",
                    fontsize=9, color=MUTED, style="italic")
            continue
        ax.barh(yy, v, height=bar_h * 0.92, color=color, edgecolor="none", zorder=3)
        ax.text(v + vmax * 0.008, yy, f"{v:.1f}", va="center", ha="left",
                fontsize=8.5 if nser > 2 else 10, color=INK, fontweight="bold", zorder=4)

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=10.2)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(total - 0.2, -0.6)
    ax.set_xlim(0, vmax * 1.12)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", labelsize=9, length=0)
    ax.set_xlabel("tokens / second (higher is better)", fontsize=9.5, labelpad=6)

    trans = transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for yy, title in headers:
        ax.text(0.03, yy + 0.25, title, transform=trans, fontsize=12, fontweight="bold",
                color=INK, va="center", ha="left")
        ax.plot([0.03, 0.955], [yy + 0.6, yy + 0.6], transform=trans, color="#d0d0d0",
                linewidth=0.8, clip_on=False)

    fig.text(0.03, 1 - 0.36 / height, spec["title"], fontsize=20, fontweight="bold",
             color=INK, ha="left", va="center")
    fig.text(0.03, 1 - 0.74 / height, spec["subtitle"], fontsize=11.5, color=MUTED,
             ha="left", va="center")
    handles = [Patch(facecolor=s["color"], label=s["label"]) for s in series]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.025, 1 - 1.10 / height),
               ncol=nser, frameon=False, fontsize=9.5, handlelength=1.3, columnspacing=1.4)
    if spec["footnote"]:
        fig.text(0.03, 0.28 / height, spec["footnote"], fontsize=8, color=MUTED,
                 ha="left", va="center", wrap=True)
    if spec["watermark"]:
        fig.text(0.6, 0.5, spec["watermark"], fontsize=30, color="#cc0000", alpha=0.18,
                 ha="center", va="center", rotation=20, fontweight="bold")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "section"


def render_all(spec: dict, out: Path, dpi: int, split: bool) -> list[Path]:
    written = [render(spec, out, dpi)]
    if split:
        seen: dict[str, int] = {}
        for sec in spec["sections"]:
            base = slug(sec["title"])
            n = seen.get(base, 0) + 1
            seen[base] = n
            suf = f"{base}-{n}" if n > 1 else base
            sub = dict(spec, sections=[sec])
            written.append(render(sub, out.with_name(f"{out.stem}-{suf}{out.suffix}"), dpi))
    return written


# --------------------------------------------------------------------------- PNG check

def check_png(path: Path, min_dpi: int | None = None) -> tuple[int, int]:
    """Validate PNG signature, IHDR, CRCs and IEND without third-party libs. Returns (w, h)."""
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
    try:  # decode pixels too when Pillow is around
        from PIL import Image
        with Image.open(path) as im:
            im.load()
            if im.size != (w, h):
                raise ValueError(f"{path}: Pillow size {im.size} != IHDR {(w, h)}")
    except ImportError:
        pass
    return w, h


# --------------------------------------------------------------------------- self-test

def self_test_spec() -> dict:
    """Synthetic layout data. These values are NOT measurements."""
    def row(label, a=None, b=None, c=None):
        return {"label": label, "values": {"lossless": a, "balanced": b, "speed": c}}
    return {
        "subtitle": DEFAULT_SUBTITLE,
        "footnote": "SELF-TEST: synthetic layout values, not measurements. Do not publish.",
        "watermark": "SELF-TEST · NOT DATA",
        "sections": [
            {"title": "Qwen4-35B-A3B + DFlash-2", "rows": [
                row("1× XeBit4", 100, 110, 120), row("2× XeBit4", 150, 160, 170),
                row("4× XeBit4", 200, 210, 220), row("1× UD-Q4_K_XL", 90, 95, None),
                row("2× UD-Q4_K_XL", 130, None, 140),
                row("1× GSQ-RCO-IQ3_S (16.8 GiB)", 120, {"tps": 125, "receipt": "self-test"}, 130),
                row("4× Full BF16", 80)]},
            {"title": "Flagship stack", "rows": [
                row("Inkling-2-Mini 1×", 100, 105, 110), row("Inkling-2-Mini 4×", 140, 150, 160),
                row("Qwen3.8-27B Q4_K_M + MTP 1×", 40, 45), row("Qwen3.8-27B Q4_K_M + MTP 2×", 60, 65),
                row("Gemma-4 26B-A4B 1×", 70), row("Gemma-4 26B-A4B 2×")]},
        ],
    }


def run_self_test(dpi: int) -> int:
    spec = load_spec(self_test_spec())
    # negative checks on the loader
    for bad in ({"sections": []},
                {"sections": [{"title": "x", "rows": [{"label": "r", "values": {"lossless": "fast"}}]}]},
                {"sections": [{"title": "x", "rows": [{"label": "r", "values": {"lossless": -1}}]}]},
                {"sections": [{"title": "x", "rows": [{"label": "r", "values": {"turbo": 5}}]}]}):
        try:
            load_spec(bad)
        except ReceiptError:
            continue
        print(f"FAIL: loader accepted bad input {bad}")
        return 1
    paths = render_all(spec, SELF_TEST_OUT, dpi, split=True)
    for p in paths:
        w, h = check_png(p, min_dpi=dpi)
        print(f"ok  {p}  {w}x{h}px  {p.stat().st_size} bytes  {dpi} dpi")
    print("self-test PASS")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", type=Path, help="receipts JSON")
    ap.add_argument("--output", type=Path, help="output PNG path")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--split", action="store_true", help="also write one PNG per section")
    ap.add_argument("--self-test", action="store_true", help=f"render synthetic data to {SELF_TEST_OUT} and validate")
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
        spec = load_spec(json.loads(args.input.read_text(encoding="utf-8")))
        for p in render_all(spec, args.output, args.dpi, args.split):
            w, h = check_png(p, min_dpi=args.dpi)
            print(f"wrote {p}  {w}x{h}px")
    except (ReceiptError, json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"error: {args.input}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
