#!/usr/bin/env python3
"""Wave-CP (W75M5M-Host) Deterministic Vision & Temporal-Cache Benchmark Fixtures.

Pure Python stdlib ONLY (Pillow-optional, zero external downloads, zero network,
zero GPU, zero subprocesses, zero model files, zero time.sleep).

Canonical MiniCPM-o 5.5 resolutions:
  - "1920x1080" : (1920, 1080) — 1080p (slices into 4x2 = 8 refined slices)
  - "1280x720"  : (1280, 720)  — 720p
  - "896x896"   : (896, 896)   — HD square
  - "448x448"   : (448, 448)   — SD single overview (0 slices)
  - "896x672"   : (896, 672)   — Stage 4A vis_896 parity anchor (2x2 slices)

Presets:
  - "ocr_ui"             : Dense crisp OCR / terminal / code-editor grids (5x7 bitmap font)
  - "photo_synthetic"    : Smooth multi-channel RGB gradients, color chart, diagonal frequency
                           sweeps, and multi-scale sharp checkerboards
  - "screen_share_video" : Multi-frame screen-share video sequences where exactly 6/8 slices
                           stay 100% bit-exact (even through 22-bit Pillow bicubic resize)
                           and 2/8 slices update every frame (75% temporal slice cache hits)

Usage:
  python3 -B arcane/benchmarks/vision_fixtures.py --self-test
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import math
import socket
import subprocess
import sys
from typing import Any
from unittest import mock

CANONICAL_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1920x1080": (1920, 1080),
    "1280x720": (1280, 720),
    "896x896": (896, 896),
    "448x448": (448, 448),
    "896x672": (896, 672),
}

PRESETS: tuple[str, ...] = ("ocr_ui", "photo_synthetic", "screen_share_video")

# Built-in deterministic crisp 5x7 ASCII bitmap font (pure Python stdlib, zero external fonts).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    '"': ("01010", "01010", "00000", "00000", "00000", "00000", "00000"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
    "$": ("00100", "01111", "10100", "01110", "00101", "11110", "00100"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "'": ("00100", "00100", "00000", "00000", "00000", "00000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "*": ("00000", "00100", "10101", "01110", "10101", "00100", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    ";": ("00000", "01100", "01100", "00000", "01100", "00100", "01000"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ">": ("01000", "00100", "00010", "00001", "00010", "00100", "01000"),
    "?": ("01110", "10001", "00001", "00010", "00100", "00000", "00100"),
    "@": ("01110", "10001", "10111", "10101", "10110", "10000", "01110"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "\\": ("10000", "01000", "01000", "00100", "00010", "00010", "00001"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "{": ("00110", "00100", "00100", "01000", "00100", "00100", "00110"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "}": ("01100", "00100", "00100", "00010", "00100", "00100", "01100"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "a": ("00000", "00000", "01110", "00001", "01111", "10001", "01111"),
    "b": ("10000", "10000", "11110", "10001", "10001", "10001", "11110"),
    "c": ("00000", "00000", "01110", "10000", "10000", "10001", "01110"),
    "d": ("00001", "00001", "01111", "10001", "10001", "10001", "01111"),
    "e": ("00000", "00000", "01110", "10001", "11111", "10000", "01110"),
    "f": ("00110", "01001", "01000", "11100", "01000", "01000", "01000"),
    "g": ("00000", "01111", "10001", "10001", "01111", "00001", "01110"),
    "h": ("10000", "10000", "11110", "10001", "10001", "10001", "10001"),
    "i": ("00100", "00000", "01100", "00100", "00100", "00100", "01110"),
    "j": ("00010", "00000", "00110", "00010", "00010", "10010", "01100"),
    "k": ("10000", "10000", "10010", "10100", "11000", "10100", "10010"),
    "l": ("01100", "00100", "00100", "00100", "00100", "00100", "01110"),
    "m": ("00000", "00000", "11010", "10101", "10101", "10101", "10101"),
    "n": ("00000", "00000", "11110", "10001", "10001", "10001", "10001"),
    "o": ("00000", "00000", "01110", "10001", "10001", "10001", "01110"),
    "p": ("00000", "11110", "10001", "10001", "11110", "10000", "10000"),
    "q": ("00000", "01111", "10001", "10001", "01111", "00001", "00001"),
    "r": ("00000", "00000", "10110", "11001", "10000", "10000", "10000"),
    "s": ("00000", "00000", "01111", "10000", "01110", "00001", "11110"),
    "t": ("01000", "01000", "11100", "01000", "01000", "01001", "00110"),
    "u": ("00000", "00000", "10001", "10001", "10001", "10011", "01101"),
    "v": ("00000", "00000", "10001", "10001", "10001", "01010", "00100"),
    "w": ("00000", "00000", "10001", "10001", "10101", "10101", "01010"),
    "x": ("00000", "00000", "10001", "01010", "00100", "01010", "10001"),
    "y": ("00000", "10001", "10001", "01111", "00001", "10001", "01110"),
    "z": ("00000", "00000", "11111", "00010", "00100", "01000", "11111"),
}

# Precomputed horizontal bit-runs per glyph row for fast scanline glyph rendering.
_FONT_RUNS: dict[str, tuple[tuple[tuple[int, int], ...], ...]] = {}
for _ch, _rows in _FONT_5X7.items():
    _compiled_rows = []
    for _r in _rows:
        _runs = []
        _i = 0
        while _i < 5:
            if _r[_i] == "1":
                _j = _i + 1
                while _j < 5 and _r[_j] == "1":
                    _j += 1
                _runs.append((_i, _j))
                _i = _j
            else:
                _i += 1
        _compiled_rows.append(tuple(_runs))
    _FONT_RUNS[_ch] = tuple(_compiled_rows)


@dataclass
class FixtureFrame:
    preset: str
    resolution_label: str
    width: int
    height: int
    rgb_bytes: bytes
    sha256: str
    expected_tokens: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoFixtureSequence:
    preset: str
    resolution_label: str
    width: int
    height: int
    grid_cols: int
    grid_rows: int
    frames: list[FixtureFrame]
    unchanged_slice_indices: list[int]
    changed_slice_indices: list[int]
    per_frame_slice_sha256s: list[list[str]]
    expected_cache_hit_ratio: float


# --------------------------------------------------------------------------- fast stdlib RGB24 canvas

class _Rgb24Canvas:
    """Fast scanline-based pure-Python RGB24 rasterizer (zero external dependencies)."""

    __slots__ = ("width", "height", "stride", "buf")

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (24, 28, 36)) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid canvas dimensions: {width}x{height}")
        self.width = width
        self.height = height
        self.stride = width * 3
        self.buf = bytearray((bytes(bg) * width) * height)

    def clone(self) -> "_Rgb24Canvas":
        c = object.__new__(_Rgb24Canvas)
        c.width = self.width
        c.height = self.height
        c.stride = self.stride
        c.buf = bytearray(self.buf)
        return c

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        cx0 = 0 if x0 < 0 else (self.width if x0 > self.width else x0)
        cx1 = 0 if x1 < 0 else (self.width if x1 > self.width else x1)
        cy0 = 0 if y0 < 0 else (self.height if y0 > self.height else y0)
        cy1 = 0 if y1 < 0 else (self.height if y1 > self.height else y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        span = bytes(color) * (cx1 - cx0)
        span_len = len(span)
        stride = self.stride
        buf = self.buf
        off = cy0 * stride + cx0 * 3
        for _ in range(cy0, cy1):
            buf[off:off + span_len] = span
            off += stride

    def stroke_rect(self, x0: int, y0: int, x1: int, y1: int,
                    color: tuple[int, int, int], width: int = 1) -> None:
        w = max(1, width)
        self.fill_rect(x0, y0, x1, y0 + w, color)
        self.fill_rect(x0, y1 - w, x1, y1, color)
        self.fill_rect(x0, y0, x0 + w, y1, color)
        self.fill_rect(x1 - w, y0, x1, y1, color)

    def blit_row(self, x0: int, y: int, row_rgb: bytes) -> None:
        if y < 0 or y >= self.height or x0 >= self.width:
            return
        px_w = len(row_rgb) // 3
        cx0 = max(0, x0)
        cx1 = min(self.width, x0 + px_w)
        if cx1 <= cx0:
            return
        src_off = (cx0 - x0) * 3
        dst_off = y * self.stride + cx0 * 3
        nbytes = (cx1 - cx0) * 3
        self.buf[dst_off:dst_off + nbytes] = row_rgb[src_off:src_off + nbytes]

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        color: tuple[int, int, int],
        scale: int = 2,
        max_x: int | None = None,
    ) -> None:
        if not text:
            return
        sc = max(1, scale)
        adv = 6 * sc
        limit_x = self.width if max_x is None else min(self.width, max_x)
        stride = self.stride
        buf = self.buf
        col_px = bytes(color)
        spans = [col_px * (k * sc) for k in range(6)]
        cursor_x = x
        for ch in text:
            if cursor_x + 5 * sc > limit_x:
                break
            runs = _FONT_RUNS.get(ch)
            if runs is None:
                runs = _FONT_RUNS.get(ch.upper())
            if runs is not None and cursor_x >= 0:
                for gy, row_runs in enumerate(runs):
                    if not row_runs:
                        continue
                    py0 = y + gy * sc
                    if py0 < 0 or py0 + sc > self.height:
                        continue
                    for r0, r1 in row_runs:
                        seg = spans[r1 - r0]
                        seg_len = len(seg)
                        px = cursor_x + r0 * sc
                        off = py0 * stride + px * 3
                        for _ in range(sc):
                            buf[off:off + seg_len] = seg
                            off += stride
            cursor_x += adv

    def to_bytes(self) -> bytes:
        return bytes(self.buf)


# --------------------------------------------------------------------------- MiniCPM-o 5.5 slice & 22-bit ResizeAxis math

def _py_round(x: float) -> int:
    lower = math.floor(x)
    rest = x - lower
    i = int(lower)
    if rest != 0.5:
        return i + 1 if rest > 0.5 else i
    return i if (i % 2 == 0) else i + 1


def _round_to_multiple(length: float, unit: int) -> int:
    return max(_py_round(length / float(unit)) * unit, unit)


def _best_resize(width: float, height: float, resolution: int, divisor: int, allow_upscale: bool) -> tuple[int, int]:
    if allow_upscale or width * height > float(resolution) * resolution:
        ratio = width / height
        height = int(float(resolution) / math.sqrt(ratio))
        width = int(height * ratio)
    return _round_to_multiple(width, divisor), _round_to_multiple(height, divisor)


def _best_grid(width: int, height: int, resolution: int = 448, max_slices: int = 9) -> tuple[int, int]:
    log_ratio = math.log(float(width) / height)
    area = (float(width) * height) / (float(resolution) * resolution)
    wanted = int(min(math.ceil(area), float(max_slices)))
    if wanted <= 1:
        return (0, 0)
    best = (1, 1)
    best_err = float("inf")
    for count in range(wanted - 1, wanted + 2):
        if count == 1 or count > max_slices:
            continue
        for cols in range(1, count + 1):
            if count % cols:
                continue
            rows = count // cols
            err = abs(log_ratio - math.log(float(cols) / rows))
            if err < best_err:
                best = (cols, rows)
                best_err = err
    return best


def plan_minicpmo_slices(
    width: int,
    height: int,
    *,
    scale_resolution: int = 448,
    patch_size: int = 14,
    merge: int = 4,
    max_slice_nums: int = 9,
) -> dict[str, Any]:
    """Exact pure-Python match of `b70::minicpmo_vision::plan_slices` (minicpmo_vision.hpp)."""
    divisor = patch_size * merge
    gx, gy = _best_grid(width, height, scale_resolution, max_slice_nums)
    sliced = gx > 0
    ov_w, ov_h = _best_resize(float(width), float(height), scale_resolution, divisor, not sliced)
    if not sliced:
        return {
            "overview_w": ov_w,
            "overview_h": ov_h,
            "grid_cols": 0,
            "grid_rows": 0,
            "refined_w": 0,
            "refined_h": 0,
            "cell_w": 0,
            "cell_h": 0,
            "slices": [],
        }
    cw, ch = _best_resize(
        float(_round_to_multiple(float(width), gx)) / gx,
        float(_round_to_multiple(float(height), gy)) / gy,
        scale_resolution,
        divisor,
        True,
    )
    slices = [(c * cw, r * ch, cw, ch) for r in range(gy) for c in range(gx)]
    return {
        "overview_w": ov_w,
        "overview_h": ov_h,
        "grid_cols": gx,
        "grid_rows": gy,
        "refined_w": cw * gx,
        "refined_h": ch * gy,
        "cell_w": cw,
        "cell_h": ch,
        "slices": slices,
    }


def _bicubic_kernel(x: float) -> float:
    a = -0.5
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    if x < 2.0:
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a
    return 0.0


def compute_resize_axis_22bit(inp: int, out: int) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """Exact 22-bit fixed-point Pillow BICUBIC spans & weights matching `minicpmo_vision.hpp::ResizeAxis`."""
    bits = 22
    scale = float(inp) / float(out)
    filter_scale = max(scale, 1.0)
    support = 2.0 * filter_scale
    inv_scale = 1.0 / filter_scale
    spans: list[tuple[int, int]] = []
    weights: list[list[int]] = []
    for i in range(out):
        center = (i + 0.5) * scale
        first = max(int(center - support + 0.5), 0)
        count = min(int(center + support + 0.5), inp) - first
        raw = [_bicubic_kernel((j + first - center + 0.5) * inv_scale) for j in range(count)]
        total = sum(raw)
        ws: list[int] = []
        for rv in raw:
            v = rv / total if total != 0.0 else rv
            ws.append(int(-0.5 + v * (1 << bits)) if v < 0.0 else int(0.5 + v * (1 << bits)))
        spans.append((first, count))
        weights.append(ws)
    return spans, weights


def _apply_resize_axis_pixel(
    rgb: bytes,
    w: int,
    x_spans: list[tuple[int, int]],
    x_weights: list[list[int]],
    y_spans: list[tuple[int, int]],
    y_weights: list[list[int]],
    out_x: int,
    out_y: int,
) -> tuple[int, int, int]:
    """Compute one exact 22-bit Pillow-bicubic output RGB pixel at (out_x, out_y)."""
    bits = 22
    half = 1 << (bits - 1)
    xf, xc = x_spans[out_x]
    xw = x_weights[out_x]
    yf, yc = y_spans[out_y]
    yw = y_weights[out_y]
    stride = w * 3
    sr = sg = sb = half
    for ky in range(yc):
        row_off = (yf + ky) * stride
        hr = hg = hb = half
        for kx in range(xc):
            off = row_off + (xf + kx) * 3
            wk = xw[kx]
            hr += rgb[off] * wk
            hg += rgb[off + 1] * wk
            hb += rgb[off + 2] * wk
        r_h = 0 if hr < 0 else (255 if (hr >> bits) > 255 else (hr >> bits))
        g_h = 0 if hg < 0 else (255 if (hg >> bits) > 255 else (hg >> bits))
        b_h = 0 if hb < 0 else (255 if (hb >> bits) > 255 else (hb >> bits))
        wy = yw[ky]
        sr += r_h * wy
        sg += g_h * wy
        sb += b_h * wy
    r = 0 if sr < 0 else (255 if (sr >> bits) > 255 else (sr >> bits))
    g = 0 if sg < 0 else (255 if (sg >> bits) > 255 else (sg >> bits))
    b = 0 if sb < 0 else (255 if (sb >> bits) > 255 else (sb >> bits))
    return (r, g, b)


# --------------------------------------------------------------------------- serialization & slicing helpers

def write_ppm_bytes(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Zero-dependency binary P6 PPM serializer."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PPM dimensions: {width}x{height}")
    expected = width * height * 3
    if len(rgb_bytes) != expected:
        raise ValueError(f"RGB byte length {len(rgb_bytes)} != expected {expected} ({width}x{height}x3)")
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + rgb_bytes


def _resolution_label(width: int, height: int) -> str:
    return f"{width}x{height}"


def _slice_cell_bounds(width: int, height: int, grid_cols: int, grid_rows: int) -> list[tuple[int, int, int, int]]:
    """Compute exact non-overlapping raster cell boxes (x0, y0, x1, y1) partitioning width x height."""
    xs = [(c * width) // grid_cols for c in range(grid_cols + 1)]
    ys = [(r * height) // grid_rows for r in range(grid_rows + 1)]
    return [(xs[c], ys[r], xs[c + 1], ys[r + 1]) for r in range(grid_rows) for c in range(grid_cols)]


def _hash_rgb_box(rgb: bytes | bytearray, width: int, x0: int, y0: int, x1: int, y1: int) -> str:
    h = hashlib.sha256()
    stride = width * 3
    row_bytes = (x1 - x0) * 3
    mv = memoryview(rgb)
    off = y0 * stride + x0 * 3
    for _ in range(y0, y1):
        h.update(mv[off:off + row_bytes])
        off += stride
    return h.hexdigest()


# --------------------------------------------------------------------------- Preset 1: ocr_ui

def generate_ocr_ui_frame(width: int, height: int, *, seed: int = 0) -> FixtureFrame:
    """Generate a dense crisp OCR / terminal / code-editor RGB24 frame with exact ground-truth tokens."""
    if width < 64 or height < 64:
        raise ValueError(f"Invalid resolution {width}x{height}; minimum 64x64")
    res_label = _resolution_label(width, height)
    seed_hex = f"{(seed * 0x9E37 + 0xA41B) & 0xFFFF:04X}"
    expected_tokens = [
        f"OCR-{res_label.upper()}",
        f"CRC-0x{seed_hex}",
        "DPAS_TILE(M=64,K=4304)",
        "473.40",
        "592.30",
        "SLICE_CACHE_EXACT",
    ]

    # High-contrast dark-IDE + light-table split layout with 1-px & 2-px sharp edges
    canvas = _Rgb24Canvas(width, height, bg=(18, 22, 30))
    scale = 1 if width <= 448 else (2 if width < 1280 else 3)
    line_h = 9 * scale + 3
    hdr_h = max(28, 12 * scale + 8)
    footer_h = max(22, 10 * scale + 6)

    # Top title bar with 1-px hairline accent & 2-px bottom divider
    accent = ((42 + seed * 17) & 0x7F, 128, (210 - seed * 11) & 0xFF)
    canvas.fill_rect(0, 0, width, hdr_h, (28, 36, 52))
    canvas.fill_rect(0, 0, width, 2, accent)
    canvas.fill_rect(0, hdr_h - 1, width, hdr_h, (120, 140, 170))
    canvas.draw_text(
        10, max(4, (hdr_h - 7 * scale) // 2),
        f"ARCANE IDE  {expected_tokens[0]}  {expected_tokens[1]}  SEED={seed}",
        (248, 250, 252), scale=scale, max_x=width - 10,
    )

    body_y0 = hdr_h + 2
    body_y1 = height - footer_h - 2
    split_x = int(width * 0.56)

    # Left pane: syntax-colored code editor with line numbers and 1-px gutter rule
    gutter_w = max(28, 4 * 6 * scale + 8)
    canvas.fill_rect(0, body_y0, split_x, body_y1, (15, 19, 26))
    canvas.fill_rect(0, body_y0, gutter_w, body_y1, (22, 27, 37))
    canvas.fill_rect(gutter_w, body_y0, gutter_w + 1, body_y1, (70, 82, 104))
    canvas.fill_rect(split_x, body_y0, split_x + 2, body_y1, (96, 112, 140))

    code_lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"// {expected_tokens[0]}  {expected_tokens[1]}", (130, 150, 180)),
        ("def run_vit_kernel(tile_m=64, tile_k=4304):", (102, 217, 239)),
        (f"    sig = '{expected_tokens[2]}'", (166, 226, 46)),
        (f"    mode = '{expected_tokens[5]}'", (253, 151, 31)),
        ("    rates = [473.40, 592.30, 107.40, 4833.0]", (230, 219, 116)),
        ("    for idx in range(0, 9):", (249, 38, 114)),
        ("        h = sha256(slice_rgb[idx])", (248, 248, 242)),
        ("        if h == prev_hash[idx]: hit += 1", (166, 226, 46)),
        ("    return (hit, 0x8F41C209, 22)", (102, 217, 239)),
        ("const ALIGN = 56; // 14 * 4", (174, 129, 255)),
        ("assert len(rgb) == W * H * 3", (248, 248, 242)),
        ("CHK: 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ", (255, 255, 255)),
        ("chk: abcdefghijklmnopqrstuvwxyz +-=*/()[]", (215, 225, 240)),
    ]
    y = body_y0 + 6
    lno = 1
    while y + 7 * scale < body_y1 - 4:
        text, col = code_lines[(lno - 1) % len(code_lines)]
        if lno % 2 == 0:
            canvas.fill_rect(gutter_w + 1, y - 1, split_x, y + 7 * scale + 2, (20, 25, 34))
        canvas.draw_text(4, y, f"{lno:02d}", (110, 125, 148), scale=scale, max_x=gutter_w - 2)
        canvas.draw_text(gutter_w + 6, y, text, col, scale=scale, max_x=split_x - 4)
        y += line_h
        lno += 1

    # Right-top pane: high-contrast light OCR tabular matrix with 1-px cell borders
    rt_x0 = split_x + 4
    rt_x1 = width - 4
    mid_y = body_y0 + int((body_y1 - body_y0) * 0.54)
    canvas.fill_rect(rt_x0, body_y0 + 2, rt_x1, mid_y - 2, (248, 250, 252))
    canvas.stroke_rect(rt_x0, body_y0 + 2, rt_x1, mid_y - 2, (30, 41, 59), width=2)

    tbl_rows = [
        ("METRIC", "VAL", "TAG"),
        ("DEC_Q4", "473.40", "PASS"),
        ("DEC_M2", "592.30", "PASS"),
        ("PRE_27", "4833.0", "XMX"),
        ("VIT_SD", "19.87", "22BIT"),
        ("KEY_ID", expected_tokens[1], "EXACT"),
    ]
    n_tbl = len(tbl_rows)
    row_h = max(14, (mid_y - body_y0 - 12) // n_tbl)
    tw = rt_x1 - rt_x0
    col_xs = [rt_x0, rt_x0 + int(tw * 0.36), rt_x0 + int(tw * 0.70), rt_x1]
    t_scale = max(1, scale - (1 if width <= 896 else 0))
    for ri, row in enumerate(tbl_rows):
        ry0 = body_y0 + 4 + ri * row_h
        ry1 = min(mid_y - 4, ry0 + row_h)
        if ry1 <= ry0 + 4:
            break
        bg = (28, 42, 68) if ri == 0 else ((238, 242, 247) if ri % 2 == 1 else (255, 255, 255))
        fg = (255, 255, 255) if ri == 0 else (15, 23, 42)
        canvas.fill_rect(rt_x0 + 2, ry0, rt_x1 - 2, ry1, bg)
        # 1-px crisp horizontal & vertical grid lines
        canvas.fill_rect(rt_x0 + 2, ry1 - 1, rt_x1 - 2, ry1, (100, 116, 139))
        for ci, cell in enumerate(row):
            cx0, cx1 = col_xs[ci], col_xs[ci + 1]
            if ci > 0:
                canvas.fill_rect(cx0, ry0, cx0 + 1, ry1, (100, 116, 139))
            canvas.draw_text(cx0 + 4, ry0 + max(2, (ry1 - ry0 - 7 * t_scale) // 2), cell, fg,
                             scale=t_scale, max_x=cx1 - 2)

    # Right-bottom pane: terminal log + 1-px high-frequency edge test bar
    rb_y0 = mid_y + 2
    canvas.fill_rect(rt_x0, rb_y0, rt_x1, body_y1, (10, 14, 18))
    canvas.stroke_rect(rt_x0, rb_y0, rt_x1, body_y1, (64, 196, 128), width=1)
    term_lines = [
        f"$ bench --res {res_label} --seed {seed}",
        f"[OK] {expected_tokens[0]} {expected_tokens[1]}",
        f"[OK] {expected_tokens[2]}",
        f"[OK] {expected_tokens[5]} 473.40 592.30",
        "[EDGE] ||||====----++++####",
    ]
    ty = rb_y0 + 6
    for idx, tline in enumerate(term_lines):
        if ty + 7 * t_scale >= body_y1 - 12:
            break
        col = (80, 250, 123) if idx % 2 == 1 else (220, 235, 245)
        canvas.draw_text(rt_x0 + 6, ty, tline, col, scale=t_scale, max_x=rt_x1 - 4)
        ty += 8 * t_scale + 4

    # 1-px & 2-px high-frequency alternating edge strip at bottom of terminal pane
    strip_y = max(rb_y0 + 4, body_y1 - 10)
    if strip_y + 6 < body_y1:
        sw = rt_x1 - rt_x0 - 8
        if sw > 4:
            row_1px = (b"\xff\xff\xff\x00\x00\x00" * ((sw // 2) + 1))[:sw * 3]
            row_2px = (b"\xff\xff\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00" * ((sw // 4) + 1))[:sw * 3]
            canvas.blit_row(rt_x0 + 4, strip_y, row_1px)
            canvas.blit_row(rt_x0 + 4, strip_y + 1, row_1px)
            canvas.blit_row(rt_x0 + 4, strip_y + 3, row_2px)
            canvas.blit_row(rt_x0 + 4, strip_y + 4, row_2px)

    # Bottom status bar
    canvas.fill_rect(0, height - footer_h, width, height, (24, 34, 52))
    canvas.fill_rect(0, height - footer_h, width, height - footer_h + 1, accent)
    canvas.draw_text(
        10, height - footer_h + max(3, (footer_h - 7 * max(1, scale - 1)) // 2),
        f"UTF-8 | {res_label} | {expected_tokens[5]} | {expected_tokens[1]}",
        (210, 224, 240), scale=max(1, scale - 1), max_x=width - 10,
    )

    rgb = canvas.to_bytes()
    return FixtureFrame(
        preset="ocr_ui",
        resolution_label=res_label,
        width=width,
        height=height,
        rgb_bytes=rgb,
        sha256=hashlib.sha256(rgb).hexdigest(),
        expected_tokens=expected_tokens,
        metadata={"seed": seed, "font": "builtin_5x7_bitmap", "high_freq_edges": True},
    )


# --------------------------------------------------------------------------- Preset 2: photo_synthetic

_COLOR_CHART_24: tuple[tuple[int, int, int], ...] = (
    (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
    (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
    (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
    (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
)


def _clamp_add_table(delta: int) -> bytes:
    """O(1) 256-byte translation table mapping byte b -> clamp(b + delta, 0, 255)."""
    if delta >= 255:
        return b"\xff" * 256
    if delta <= -255:
        return b"\x00" * 256
    if delta >= 0:
        return bytes(range(delta, 256)) + (b"\xff" * delta)
    k = -delta
    return (b"\x00" * k) + bytes(range(0, 256 - k))


def generate_photo_synthetic_frame(width: int, height: int, *, seed: int = 0) -> FixtureFrame:
    """Generate photo-like smooth RGB gradients, color chart, diagonal sweeps, and sharp checkerboards."""
    if width < 64 or height < 64:
        raise ValueError(f"Invalid resolution {width}x{height}; minimum 64x64")
    res_label = _resolution_label(width, height)
    canvas = _Rgb24Canvas(width, height, bg=(128, 128, 128))

    # 1. Full-frame smooth multi-channel 2D RGB gradient backdrop (C-speed bytes.translate scanlines)
    seed_phase = (seed * 31) % 256
    base_row = bytearray(width * 3)
    inv_w = 1.0 / max(1, width - 1)
    for x in range(width):
        t = x * inv_w
        r = int(127.5 + 100.0 * math.sin(2.0 * math.pi * t + seed_phase * 0.02))
        g = int(127.5 + 100.0 * math.cos(1.5 * math.pi * t + 0.7))
        b = int(40.0 + 185.0 * t)
        o = x * 3
        base_row[o] = r
        base_row[o + 1] = g
        base_row[o + 2] = b
    base_row_b = bytes(base_row)
    inv_h = 1.0 / max(1, height - 1)
    stride = canvas.stride
    buf = canvas.buf
    for y in range(height):
        dy = int(round((y * inv_h - 0.5) * 140.0))
        tbl = _clamp_add_table(dy)
        off = y * stride
        buf[off:off + stride] = base_row_b.translate(tbl)

    # 2. Top-left quadrant: 6x4 high-contrast Macbeth-style color-chart tiles
    pad = max(8, min(width, height) // 40)
    mid_x = width // 2
    mid_y = height // 2
    chart_x0, chart_y0 = pad, pad
    chart_x1, chart_y1 = mid_x - pad, mid_y - pad
    canvas.fill_rect(chart_x0, chart_y0, chart_x1, chart_y1, (20, 20, 22))
    gap = max(3, pad // 4)
    cw = max(8, (chart_x1 - chart_x0 - gap * 7) // 6)
    ch = max(8, (chart_y1 - chart_y0 - gap * 5) // 4)
    for idx, col in enumerate(_COLOR_CHART_24):
        gx, gy = idx % 6, idx // 6
        px0 = chart_x0 + gap + gx * (cw + gap)
        py0 = chart_y0 + gap + gy * (ch + gap)
        canvas.fill_rect(px0, py0, px0 + cw, py0 + ch, col)

    # 3. Top-right quadrant: diagonal frequency sweep (chirp stripes via fast shifted row slices)
    sw_x0, sw_y0 = mid_x + pad, pad
    sw_x1, sw_y1 = width - pad, mid_y - pad
    sw_w = max(16, sw_x1 - sw_x0)
    sw_h = max(16, sw_y1 - sw_y0)
    sweep_len = sw_w + sw_h
    sweep_row = bytearray(sweep_len * 3)
    for i in range(sweep_len):
        u = i / float(max(1, sweep_len))
        # Chirp frequency increases smoothly across diagonal
        phase = 2.0 * math.pi * (4.0 * u + 36.0 * u * u) + seed * 0.35
        v_r = int(127.5 + 127.5 * math.sin(phase))
        v_g = int(127.5 + 127.5 * math.sin(phase + 2.094))
        v_b = int(127.5 + 127.5 * math.sin(phase + 4.188))
        o = i * 3
        sweep_row[o] = v_r
        sweep_row[o + 1] = v_g
        sweep_row[o + 2] = v_b
    sweep_b = bytes(sweep_row)
    for ry in range(sw_h):
        src_o = ry * 3
        canvas.blit_row(sw_x0, sw_y0 + ry, sweep_b[src_o:src_o + sw_w * 3])
    canvas.stroke_rect(sw_x0, sw_y0, sw_x1, sw_y1, (255, 255, 255), width=2)

    # 4. Bottom-left quadrant: multi-scale sharp checkerboards (1px, 2px, 4px, 8px) to stress bicubic overshoot/clamp
    cb_x0, cb_y0 = pad, mid_y + pad
    cb_x1, cb_y1 = mid_x - pad, height - pad
    cb_w = max(16, cb_x1 - cb_x0)
    cb_h = max(16, cb_y1 - cb_y0)
    scales = (1, 2, 4, 8)
    band_h = max(4, cb_h // len(scales))
    for bi, blk in enumerate(scales):
        by0 = cb_y0 + bi * band_h
        by1 = cb_y1 if bi == len(scales) - 1 else min(cb_y1, by0 + band_h)
        c_hi = (255, 255, 255) if bi % 2 == 0 else (255, 240, 20)
        c_lo = (0, 0, 0) if bi % 2 == 0 else (15, 20, 240)
        pair_a = bytes(c_hi) * blk + bytes(c_lo) * blk
        pair_b = bytes(c_lo) * blk + bytes(c_hi) * blk
        reps = (cb_w // (2 * blk)) + 2
        row_a = (pair_a * reps)[:cb_w * 3]
        row_b = (pair_b * reps)[:cb_w * 3]
        for y in range(by0, by1):
            use_a = (((y - by0) // blk) & 1) == 0
            canvas.blit_row(cb_x0, y, row_a if use_a else row_b)
    canvas.stroke_rect(cb_x0, cb_y0, cb_x1, cb_y1, (240, 240, 240), width=2)

    # 5. Bottom-right quadrant: smooth specular sphere/horizon bands + crisp label tag
    br_x0, br_y0 = mid_x + pad, mid_y + pad
    br_x1, br_y1 = width - pad, height - pad
    br_w = max(16, br_x1 - br_x0)
    br_h = max(16, br_y1 - br_y0)
    # Build smooth RGB rainbow strip + radial highlight box
    br_base = bytearray(br_w * 3)
    for x in range(br_w):
        u = x / float(max(1, br_w - 1))
        o = x * 3
        br_base[o] = int(255.0 * (0.5 + 0.5 * math.cos(math.pi * u)))
        br_base[o + 1] = int(255.0 * math.sin(math.pi * u))
        br_base[o + 2] = int(255.0 * u)
    br_base_b = bytes(br_base)
    for ry in range(br_h):
        dy = int(round((0.5 - ry / float(max(1, br_h - 1))) * 110.0))
        canvas.blit_row(br_x0, br_y0 + ry, br_base_b.translate(_clamp_add_table(dy)))
    # Crisp specular white/black boundary target in center of bottom-right
    cx, cy = (br_x0 + br_x1) // 2, (br_y0 + br_y1) // 2
    rad = max(12, min(br_w, br_h) // 5)
    canvas.fill_rect(cx - rad, cy - rad, cx + rad, cy + rad, (255, 255, 255))
    canvas.stroke_rect(cx - rad, cy - rad, cx + rad, cy + rad, (0, 0, 0), width=3)
    canvas.stroke_rect(br_x0, br_y0, br_x1, br_y1, (255, 255, 255), width=2)

    rgb = canvas.to_bytes()
    return FixtureFrame(
        preset="photo_synthetic",
        resolution_label=res_label,
        width=width,
        height=height,
        rgb_bytes=rgb,
        sha256=hashlib.sha256(rgb).hexdigest(),
        expected_tokens=[f"PHOTO-{res_label.upper()}"],
        metadata={
            "seed": seed,
            "regions": ("2d_rgb_gradient", "color_chart_24", "diagonal_chirp_sweep", "checkerboard_1_2_4_8px"),
        },
    )


# --------------------------------------------------------------------------- Preset 3: screen_share_video

def _conservative_bicubic_margin_px(
    width: int,
    height: int,
    grid_cols: int,
    grid_rows: int,
) -> int:
    """Compute conservative interior padding inside dynamic cells so 22-bit bicubic resize never bleeds out."""
    plan = plan_minicpmo_slices(width, height)
    support_px = 4
    if plan["refined_w"] > 0 and plan["refined_h"] > 0:
        sx = max(float(width) / float(plan["refined_w"]), 1.0)
        sy = max(float(height) / float(plan["refined_h"]), 1.0)
        support_px = max(support_px, int(math.ceil(2.0 * max(sx, sy))) + 2)
    cell_w = width // grid_cols
    cell_h = height // grid_rows
    # Target >= 16 px padding (24 px at 1080p) while leaving comfortable drawable interior on smaller grids.
    desired = max(16, support_px * 4)
    max_safe = max(support_px + 2, min(cell_w, cell_h) // 4)
    return min(desired, max_safe)


def generate_screen_share_sequence(
    width: int = 1920,
    height: int = 1080,
    *,
    n_frames: int = 8,
    grid_cols: int = 4,
    grid_rows: int = 2,
    dynamic_cells: tuple[tuple[int, int], ...] = ((3, 0), (3, 1)),
    seed: int = 0,
) -> VideoFixtureSequence:
    """Generate a deterministic screen-share sequence with bit-exact static slices and live dynamic panes."""
    if width < 64 or height < 64:
        raise ValueError(f"Invalid resolution {width}x{height}; minimum 64x64")
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    if grid_cols < 1 or grid_rows < 1:
        raise ValueError(f"Invalid grid {grid_cols}x{grid_rows}")
    for col, row in dynamic_cells:
        if not (0 <= col < grid_cols and 0 <= row < grid_rows):
            raise ValueError(f"dynamic cell {(col, row)} out of bounds for {grid_cols}x{grid_rows} grid")

    res_label = _resolution_label(width, height)
    cells = _slice_cell_bounds(width, height, grid_cols, grid_rows)
    dyn_set = {row * grid_cols + col for col, row in dynamic_cells}
    margin = _conservative_bicubic_margin_px(width, height, grid_cols, grid_rows)
    scale = 1 if width < 896 else (2 if width < 1600 else 3)
    sm_scale = max(1, scale - 1)

    # Render static screen-share base frame ONCE
    base = _Rgb24Canvas(width, height, bg=(18, 22, 30))
    pane_titles = [
        ("EXPLORER", (26, 32, 44), (102, 217, 239)),
        ("EDITOR: minicpmo_vision.hpp", (20, 26, 36), (166, 226, 46)),
        ("PERF MATRIX (B70)", (24, 30, 42), (253, 151, 31)),
        ("LIVE TERMINAL", (14, 18, 24), (80, 250, 123)),
        ("DOCUMENTS / SPEC", (245, 247, 250), (30, 41, 59)),
        ("VIT MERGER GRAPH", (22, 28, 38), (174, 129, 255)),
        ("MEMORY & VRAM", (26, 32, 46), (230, 219, 116)),
        ("LIVE CLOCK & TELEMETRY", (16, 22, 32), (249, 38, 114)),
    ]
    for s_idx, (x0, y0, x1, y1) in enumerate(cells):
        title, bg_col, accent_col = pane_titles[s_idx % len(pane_titles)]
        is_light = sum(bg_col) > 500
        fg_col = (15, 23, 42) if is_light else (232, 238, 246)
        base.fill_rect(x0, y0, x1, y1, bg_col)
        # Keep outer cell borders strictly static even on dynamic cells!
        base.stroke_rect(x0, y0, x1, y1, (58, 70, 92), width=2)
        if s_idx not in dyn_set:
            hdr_y1 = min(y1 - 4, y0 + max(18, 9 * sm_scale + 8))
            base.fill_rect(x0 + 2, y0 + 2, x1 - 2, hdr_y1, (32, 42, 60) if not is_light else (226, 232, 240))
            base.fill_rect(x0 + 2, hdr_y1, x1 - 2, hdr_y1 + 1, accent_col)
            base.draw_text(x0 + 8, y0 + 5, title, accent_col if not is_light else fg_col,
                           scale=sm_scale, max_x=x1 - 6)
            # Static structured content inside each static pane
            cy = hdr_y1 + 10
            row_step = 9 * sm_scale + 4
            for li in range(12):
                if cy + 7 * sm_scale >= y1 - 8:
                    break
                line_txt = f"S{s_idx:02d}-L{li:02d} STATIC_SLICE_{s_idx} SEED={seed}"
                base.draw_text(x0 + 8, cy, line_txt, fg_col, scale=sm_scale, max_x=x1 - 8)
                cy += row_step
        else:
            # Draw static safe border frame around dynamic interior (margin px away from all 4 cell edges)
            ix0, iy0, ix1, iy1 = x0 + margin, y0 + margin, x1 - margin, y1 - margin
            if ix1 > ix0 + 8 and iy1 > iy0 + 8:
                base.stroke_rect(ix0 - 2, iy0 - 2, ix1 + 2, iy1 + 2, accent_col, width=2)

    frames: list[FixtureFrame] = []
    per_frame_slice_sha256s: list[list[str]] = []
    mutated_boxes: list[tuple[int, int, int, int]] = []
    for s_idx in sorted(dyn_set):
        x0, y0, x1, y1 = cells[s_idx]
        mutated_boxes.append((x0 + margin, y0 + margin, x1 - margin, y1 - margin))

    for f_idx in range(n_frames):
        frame_canvas = base.clone()
        frame_tokens = [f"SCREEN-{res_label.upper()}", f"FRAME-{f_idx:02d}"]
        for ord_i, s_idx in enumerate(sorted(dyn_set)):
            x0, y0, x1, y1 = cells[s_idx]
            ix0, iy0, ix1, iy1 = x0 + margin, y0 + margin, x1 - margin, y1 - margin
            iw = max(1, ix1 - ix0)
            ih = max(1, iy1 - iy0)
            # Clear strictly inside [ix0, ix1) x [iy0, iy1) — ZERO writes within `margin` px of cell edge!
            bg_dyn = (12, 16, 22) if ord_i == 0 else (16, 20, 30)
            frame_canvas.fill_rect(ix0, iy0, ix1, iy1, bg_dyn)
            if ord_i == 0:
                # Dynamic pane A: live scrolling terminal log
                tok = f"TERM-TICK-{f_idx:02d}"
                frame_tokens.append(tok)
                frame_canvas.draw_text(ix0 + 6, iy0 + 6, f"LIVE LOG {tok}", (80, 250, 123),
                                       scale=sm_scale, max_x=ix1 - 4)
                line_step = 9 * sm_scale + 4
                for li in range(8):
                    ly = iy0 + 8 + (li + 1) * line_step
                    if ly + 7 * sm_scale >= iy1 - 6:
                        break
                    seq_num = f_idx * 10 + li + seed
                    col = (248, 248, 242) if li != (f_idx % 5) else (255, 210, 80)
                    frame_canvas.draw_text(
                        ix0 + 6, ly, f"[{seq_num:04d}] TOK/S={450 + seq_num % 40}",
                        col, scale=sm_scale, max_x=ix1 - 4,
                    )
            else:
                # Dynamic pane B: live clock + moving progress bar + changing telemetry counter
                tok = f"CLK-00:00:{f_idx:02d}"
                frame_tokens.append(tok)
                frame_canvas.draw_text(ix0 + 6, iy0 + 6, tok, (255, 120, 160),
                                       scale=sm_scale, max_x=ix1 - 4)
                frame_canvas.draw_text(
                    ix0 + 6, iy0 + 10 + 9 * sm_scale, f"FPS_E2E={12 + f_idx}.{seed % 10}",
                    (102, 217, 239), scale=sm_scale, max_x=ix1 - 4,
                )
                bar_y0 = iy0 + max(24, ih // 2)
                bar_y1 = min(iy1 - 6, bar_y0 + max(10, ih // 7))
                if bar_y1 > bar_y0 + 2 and iw > 16:
                    frame_canvas.stroke_rect(ix0 + 6, bar_y0, ix1 - 6, bar_y1, (148, 163, 184), width=1)
                    fill_w = max(2, ((iw - 14) * ((f_idx % 8) + 1)) // 8)
                    frame_canvas.fill_rect(ix0 + 7, bar_y0 + 1, ix0 + 7 + fill_w, bar_y1 - 1,
                                           (40 + (f_idx * 25) % 200, 190, 110))

        rgb = frame_canvas.to_bytes()
        slice_hashes = [_hash_rgb_box(rgb, width, x0, y0, x1, y1) for (x0, y0, x1, y1) in cells]
        per_frame_slice_sha256s.append(slice_hashes)
        frames.append(FixtureFrame(
            preset="screen_share_video",
            resolution_label=res_label,
            width=width,
            height=height,
            rgb_bytes=rgb,
            sha256=hashlib.sha256(rgb).hexdigest(),
            expected_tokens=frame_tokens,
            metadata={
                "frame_index": f_idx,
                "n_frames": n_frames,
                "seed": seed,
                "grid_cols": grid_cols,
                "grid_rows": grid_rows,
                "dynamic_cells": [list(c) for c in dynamic_cells],
                "bicubic_boundary_margin_px": margin,
                "mutated_boxes_px": [list(b) for b in mutated_boxes],
            },
        ))

    total_slices = grid_cols * grid_rows
    unchanged: list[int] = []
    changed: list[int] = []
    for s_idx in range(total_slices):
        col_hashes = [per_frame_slice_sha256s[f][s_idx] for f in range(n_frames)]
        if len(set(col_hashes)) == 1:
            unchanged.append(s_idx)
        else:
            changed.append(s_idx)

    # Exact warm-frame temporal cache hit ratio across frames 1..n_frames-1
    if n_frames >= 2:
        hits = 0
        lookups = (n_frames - 1) * total_slices
        for f in range(1, n_frames):
            for s_idx in range(total_slices):
                if per_frame_slice_sha256s[f][s_idx] == per_frame_slice_sha256s[f - 1][s_idx]:
                    hits += 1
        hit_ratio = round(hits / float(lookups), 6)
    else:
        hit_ratio = 0.0

    return VideoFixtureSequence(
        preset="screen_share_video",
        resolution_label=res_label,
        width=width,
        height=height,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        frames=frames,
        unchanged_slice_indices=unchanged,
        changed_slice_indices=changed,
        per_frame_slice_sha256s=per_frame_slice_sha256s,
        expected_cache_hit_ratio=hit_ratio,
    )


def generate_fixture(
    preset: str,
    resolution: str = "1920x1080",
    *,
    n_frames: int = 8,
    seed: int = 0,
) -> FixtureFrame | VideoFixtureSequence:
    """Unified dispatcher for canonical MiniCPM-o 5.5 vision fixtures."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown fixture preset {preset!r}; expected one of {PRESETS}")
    if resolution not in CANONICAL_RESOLUTIONS:
        raise ValueError(f"Unknown resolution {resolution!r}; expected one of {tuple(CANONICAL_RESOLUTIONS)}")
    w, h = CANONICAL_RESOLUTIONS[resolution]
    if preset == "ocr_ui":
        return generate_ocr_ui_frame(w, h, seed=seed)
    if preset == "photo_synthetic":
        return generate_photo_synthetic_frame(w, h, seed=seed)
    return generate_screen_share_sequence(w, h, n_frames=n_frames, seed=seed)


# --------------------------------------------------------------------------- strictly offline/inert self-test

def run_self_test() -> int:
    """Inert CPU-only self-test: GPU=0 SUBPROCESS=0 NETWORK=0 MODELS=0."""
    checks = 0

    def _check(cond: bool, msg: str) -> None:
        nonlocal checks
        if not cond:
            raise AssertionError(f"SELF_TEST_FAIL: {msg}")
        checks += 1

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("vision_fixtures --self-test must stay strictly offline/inert")

    with (
        mock.patch.object(subprocess, "Popen", side_effect=_forbid),
        mock.patch.object(subprocess, "run", side_effect=_forbid),
        mock.patch.object(socket, "socket", side_effect=_forbid),
    ):
        # 0. Prove inertness guards are armed
        for fn in (subprocess.Popen, subprocess.run, socket.socket):
            trapped = False
            try:
                fn()
            except AssertionError:
                trapped = True
            _check(trapped, f"inertness guard did not trap {fn}")

        # 1. All 5 canonical resolutions x ocr_ui & photo_synthetic
        _check(len(CANONICAL_RESOLUTIONS) == 5, "expected 5 canonical resolutions")
        for res_label, (w, h) in CANONICAL_RESOLUTIONS.items():
            expected_len = w * h * 3
            for preset in ("ocr_ui", "photo_synthetic"):
                f1 = generate_fixture(preset, res_label, seed=0)
                f2 = generate_fixture(preset, res_label, seed=0)
                _check(isinstance(f1, FixtureFrame) and isinstance(f2, FixtureFrame), f"{preset}@{res_label} type")
                _check((f1.width, f1.height) == (w, h) and f1.resolution_label == res_label,
                       f"{preset}@{res_label} dims")
                _check(len(f1.rgb_bytes) == expected_len, f"{preset}@{res_label} byte length")
                _check(f1.sha256 == f2.sha256 and f1.rgb_bytes == f2.rgb_bytes,
                       f"{preset}@{res_label} determinism failed")
                # Non-trivial pixel variance check across sampled channels
                uniq = len(set(f1.rgb_bytes[::97]))
                _check(uniq > 12, f"{preset}@{res_label} low pixel variance ({uniq})")
                ppm = write_ppm_bytes(w, h, f1.rgb_bytes)
                hdr = f"P6\n{w} {h}\n255\n".encode("ascii")
                _check(ppm.startswith(hdr) and len(ppm) == len(hdr) + expected_len,
                       f"{preset}@{res_label} PPM serialization failed")
                if preset == "ocr_ui":
                    _check(len(f1.expected_tokens) >= 4, f"ocr_ui@{res_label} missing expected_tokens")

        # 2. 8-frame 1920x1080 screen_share_video sequence (6/8 bit-exact static + 2/8 changing)
        seq = generate_fixture("screen_share_video", "1920x1080", n_frames=8, seed=0)
        _check(isinstance(seq, VideoFixtureSequence), "screen_share_video must return VideoFixtureSequence")
        _check(len(seq.frames) == 8 and (seq.width, seq.height) == (1920, 1080), "expected 8x 1920x1080 frames")
        _check((seq.grid_cols, seq.grid_rows) == (4, 2), "expected 4x2 slice grid")
        _check(seq.unchanged_slice_indices == [0, 1, 2, 4, 5, 6],
               f"expected 6 static slices [0,1,2,4,5,6], got {seq.unchanged_slice_indices}")
        _check(seq.changed_slice_indices == [3, 7],
               f"expected 2 dynamic slices [3,7], got {seq.changed_slice_indices}")
        _check(seq.expected_cache_hit_ratio == 0.75,
               f"expected cache hit ratio 0.75, got {seq.expected_cache_hit_ratio}")
        # Verify EVERY frame's raw RGB size & consecutive frame changes on slices 3 and 7
        for f_idx, fr in enumerate(seq.frames):
            _check(len(fr.rgb_bytes) == 1920 * 1080 * 3, f"frame {f_idx} wrong byte length")
            if f_idx > 0:
                for s_idx in seq.unchanged_slice_indices:
                    _check(seq.per_frame_slice_sha256s[f_idx][s_idx] == seq.per_frame_slice_sha256s[0][s_idx],
                           f"static slice {s_idx} drifted on frame {f_idx}")
                for s_idx in seq.changed_slice_indices:
                    _check(seq.per_frame_slice_sha256s[f_idx][s_idx] != seq.per_frame_slice_sha256s[f_idx - 1][s_idx],
                           f"dynamic slice {s_idx} failed to update on frame {f_idx}")

        # 3. Exact 22-bit Pillow-bicubic ResizeAxis proof on MiniCPM-o 5.5 1920x1080 -> 1792x896 (4x2 refined grid)
        plan = plan_minicpmo_slices(1920, 1080)
        _check((plan["grid_cols"], plan["grid_rows"]) == (4, 2)
               and (plan["refined_w"], plan["refined_h"]) == (1792, 896),
               f"unexpected MiniCPM-o 1080p slice plan: {plan}")
        x_spans, x_weights = compute_resize_axis_22bit(1920, plan["refined_w"])
        y_spans, y_weights = compute_resize_axis_22bit(1080, plan["refined_h"])
        mut_boxes = seq.frames[0].metadata["mutated_boxes_px"]
        for s_idx in seq.unchanged_slice_indices:
            sx, sy, sw, sh = plan["slices"][s_idx]
            rx0 = x_spans[sx][0]
            rx1 = x_spans[sx + sw - 1][0] + x_spans[sx + sw - 1][1]
            ry0 = y_spans[sy][0]
            ry1 = y_spans[sy + sh - 1][0] + y_spans[sy + sh - 1][1]
            for mx0, my0, mx1, my1 in mut_boxes:
                overlaps = (rx0 < mx1) and (mx0 < rx1) and (ry0 < my1) and (my0 < ry1)
                _check(not overlaps,
                       f"22-bit bicubic receptive field of static slice {s_idx} ({rx0}..{rx1},{ry0}..{ry1}) "
                       f"overlaps mutated box ({mx0}..{mx1},{my0}..{my1})")
            # Direct 22-bit bicubic pixel-equality check along the boundary facing dynamic column 3
            edge_x = sx + sw - 1
            sample_ys = (sy, sy + sh // 4, sy + sh // 2, sy + sh - 1)
            f0_px = [_apply_resize_axis_pixel(seq.frames[0].rgb_bytes, 1920, x_spans, x_weights, y_spans, y_weights, edge_x, py)
                     for py in sample_ys]
            f7_px = [_apply_resize_axis_pixel(seq.frames[7].rgb_bytes, 1920, x_spans, x_weights, y_spans, y_weights, edge_x, py)
                     for py in sample_ys]
            _check(f0_px == f7_px, f"22-bit bicubic boundary pixels differed on static slice {s_idx}")

        # 4. Deterministic repeatability & prefix invariance of screen_share_video
        seq2 = generate_screen_share_sequence(1920, 1080, n_frames=2, seed=0)
        _check(seq2.frames[0].sha256 == seq.frames[0].sha256 and seq2.frames[1].sha256 == seq.frames[1].sha256,
               "screen_share_video prefix repeatability failed")
        seq_rep = generate_fixture("screen_share_video", "1920x1080", n_frames=8, seed=0)
        _check(seq_rep.per_frame_slice_sha256s == seq.per_frame_slice_sha256s
               and [f.sha256 for f in seq_rep.frames] == [f.sha256 for f in seq.frames],
               "screen_share_video full 8-frame repeatability failed")

        # 5. Clean error rejection for invalid preset, invalid resolution, and invalid PPM size
        for bad_call, desc in (
            (lambda: generate_fixture("bogus_preset", "1920x1080"), "invalid preset"),
            (lambda: generate_fixture("ocr_ui", "123x456"), "invalid resolution"),
            (lambda: write_ppm_bytes(16, 16, b"\x00" * 10), "mismatched PPM byte length"),
        ):
            raised = False
            try:
                bad_call()
            except ValueError:
                raised = True
            _check(raised, f"expected ValueError for {desc}")

    print(f"SELF_TEST_PASS checks={checks} failures=0 GPU=0 SUBPROCESS=0 NETWORK=0 MODELS=0")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="run strictly offline/inert fixture self-test")
    ap.add_argument("--preset", choices=PRESETS, default="ocr_ui", help="fixture preset to inspect")
    ap.add_argument("--resolution", choices=tuple(CANONICAL_RESOLUTIONS), default="1920x1080")
    ap.add_argument("--frames", type=int, default=8, help="frame count for screen_share_video")
    ap.add_argument("--seed", type=int, default=0, help="deterministic seed")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    res = generate_fixture(args.preset, args.resolution, n_frames=args.frames, seed=args.seed)
    if isinstance(res, VideoFixtureSequence):
        print(
            f"preset={res.preset} res={res.resolution_label} frames={len(res.frames)} "
            f"grid={res.grid_cols}x{res.grid_rows} unchanged={res.unchanged_slice_indices} "
            f"changed={res.changed_slice_indices} expected_cache_hit_ratio={res.expected_cache_hit_ratio}"
        )
    else:
        print(
            f"preset={res.preset} res={res.resolution_label} bytes={len(res.rgb_bytes)} "
            f"sha256={res.sha256[:16]} tokens={len(res.expected_tokens)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
