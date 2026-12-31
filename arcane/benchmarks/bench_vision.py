#!/usr/bin/env python3
"""Wave-16N / Wave-CK Vision & MiniCPM-o 5.5 E2E Stage-Timer Benchmark Suite for Arcane.

Generates deterministic synthetic multimodal benchmarks at legacy and MiniCPM-o 5.5 resolutions:
  Legacy OCR / Table / Browser suite:
  - 512x512   (ocr_512):        Crisp invoice + monospace code receipt with ground-truth tokens
  - 1024x1024 (table_1024):     4-column benchmark table + architecture block diagram
  - 1920x1080 (browser_1080p):  Realistic Chromium browser UI with omnibox, modal, toast,
                                and 6 distinct labeled buttons (including "Deploy Model")

  MiniCPM-o 5.5 full-detail resolution suite (`--suite minicpmo`):
  - 1920x1080 (minicpmo_1080p): 1080p full-HD browser/telemetry UI
  - 1280x720  (minicpmo_720p):  720p live stream telemetry monitor
  - 896x896   (minicpmo_896x896): HD 2x2 tile chart
  - 448x448   (minicpmo_448x448): SD single-overview receipt (chunks=64)
  - 896x672   (vis_896):        Stage 4A parity anchor (overview + 2x2 slices, chunks=63,63,63,63,63)

Supports two benchmark execution backends:
  1. Direct `b70_engine --serve` pipe (`I` -> `@@IMG`, `R`/`F`/`G`, `Q` -> `@@BYE`)
     measuring cold/warm encode latency, full 12-stage E2E timer breakdown, #790 unconflated FPS,
     image-to-first-token wall time, decode tok/s, seq4 burst throughput, `B70_PROF=1` stage splits,
     and `B70_VIT_XMX=0` vs `1` parity & speedup.
  2. OpenAI HTTP `/v1/chat/completions` against `universal_server.py`, supporting
     single/multi-replica parallel throughput (`ThreadPoolExecutor`) and hybrid
     text-only flagship + `--vision-helper` cold vs SHA-256 warm follow-up turns.

Usage examples:
  python3 arcane/benchmarks/bench_vision.py --self-test
  python3 arcane/benchmarks/bench_vision.py --dry-run --preset minicpm-o-5.5 --out /tmp/arcane_vision_bench.json
  python3 arcane/benchmarks/bench_vision.py --mode pipe --preset minicpm-o-5.5 --suite minicpmo --prof
  python3 arcane/benchmarks/bench_vision.py --mode pipe --preset qwen3.5-4b --compare-xmx
  python3 arcane/benchmarks/bench_vision.py --mode http --server-url http://127.0.0.1:8000 --concurrency 2
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import datetime as dt
import hashlib
import http.client
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import selectors
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
from unittest import mock
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE_BIN = REPO_ROOT / "arcane" / "build" / "arcane"
DEFAULT_SERVER_SCRIPT = REPO_ROOT / "arcane" / "serve" / "universal_server.py"
DEFAULT_OUT_JSON = Path("/tmp/arcane_vision_bench.json")

SCHEMA_VERSION = "arcane-vision-bench/v1"

LEGACY_RESOLUTION_CASES: tuple[str, ...] = ("ocr_512", "table_1024", "browser_1080p")
MINICPMO_RESOLUTION_CASES: tuple[str, ...] = (
    "minicpmo_1080p",
    "minicpmo_720p",
    "minicpmo_896x896",
    "minicpmo_448x448",
    "vis_896",
)
ALL_RESOLUTION_CASES: tuple[str, ...] = LEGACY_RESOLUTION_CASES + MINICPMO_RESOLUTION_CASES

MINICPMO_DEFAULT_MAX_SLICE_NUMS = 9
FRAME_SCOPES: tuple[str, ...] = ("fresh_full_detail", "cached", "reduced_slice", "adaptive", "unqualified")
FIXTURE_PRESETS: tuple[str, ...] = ("ocr_ui", "photo_synthetic", "screen_share_video")

STAGE_TIMER_KEYS: tuple[str, ...] = (
    "decode_ms",
    "sha256_client_ms",
    "sha256_rgb_ms",
    "ipc_tempfile_ms",
    "shm_publish_ms",
    "pil_bicubic_resize_slice_norm_ms",
    "patchify_hwc_ms",
    "index_upload_ms",
    "vit_gpu_ms",
    "d2h_h2d_handoff_ms",
    "registration_ms",
    "thinker_prefill_chunks_ms",
    "arrival_to_fed_ms",
    "arrival_to_first_token_ms",
    "arrival_to_done_ms",
)

FONT_MONO_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)
FONT_SANS_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
FONT_SANS_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)

# Compact 5x7 uppercase/ASCII bitmap font for pure-Python P6 PPM fallback when Pillow is absent.
_BITMAP_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "$": ("00100", "01111", "10100", "01110", "00101", "11110", "00100"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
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

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.5-4b": {
        "label": "Qwen3.5-4B (Q4_K_M)",
        "arch": "qwen35",
        "model": "/media/steve/extended-ssd/llm-models/canary-bench/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf",
        "vision": "/media/steve/extended-ssd/llm-models/canary-bench/Qwen3.5-4B-GGUF/mmproj-BF16.gguf",
        "cards": "4",
        "ctx": 8192,
        "env": {"B70_QWEN35_VISION_MAX_TOKENS": "2048"},
    },
    "inkling-2-mini": {
        "label": "Inkling-2-Mini + DFlash-2",
        "arch": "inkling2",
        "model": "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf",
        "vision": "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/mmproj-BF16.gguf",
        "draft": "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf",
        "cards": "4",
        "ctx": 8192,
        "env": {},
    },
    "qwen3.8-27b-tp1": {
        "label": "Qwen3.8-27B Q4_K_M + MTP (1x)",
        "arch": "qwen35",
        "model": "/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf",
        "vision": "/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/mmproj-BF16.gguf",
        "draft": "/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/mtp-Qwen3.8-27B-Q8_0.gguf",
        "spec": 3,
        "cards": "4",
        "ctx": 8192,
        "env": {"B70_QWEN35_VISION_MAX_TOKENS": "2048"},
    },
    "qwen3.8-27b-tp2": {
        "label": "Qwen3.8-27B Q4_K_M + MTP (2x)",
        "arch": "qwen35",
        "model": "/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf",
        "vision": "/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/mmproj-BF16.gguf",
        "draft": "/mnt/fast-ai/llm-models/qwen3.8-27b-gguf/mtp-Qwen3.8-27B-Q8_0.gguf",
        "spec": 3,
        "cards": "4,5",
        "ctx": 8192,
        "env": {"B70_QWEN35_VISION_MAX_TOKENS": "2048"},
    },
    "gemma-4-12b": {
        "label": "Gemma-4-12B-it (Q8_0)",
        "arch": "gemma4",
        "model": "/media/steve/extended-ssd/model-cold-storage/windows-models/gemma-4-12B-it-Q8_0.gguf",
        "vision": "/media/steve/extended-ssd/model-cold-storage/windows-models/mmproj-gemma-4-12B-it-Q8_0.gguf",
        "cards": "4",
        "ctx": 8192,
        "env": {},
    },
    "qwen4-35b-a3b-xebit4-tp2": {
        "label": "2× Qwen4-35B-A3B XeBit4 + DFlash-2",
        "arch": "qwen4exp",
        "model": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-XeBit4",
        "vision": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/mmproj-BF16.gguf",
        "dflash": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-Dflash2",
        "spec": 7,
        "cards": "0,1",
        "ctx": 8192,
        "env": {"B70_QWEN35_VISION_MAX_TOKENS": "2048"},
    },
    "qwen4-35b-a3b-ud4-tp2": {
        "label": "2× Qwen4-35B-A3B UD-Q4_K_XL + DFlash-2",
        "arch": "qwen4exp",
        "model": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "vision": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/mmproj-BF16.gguf",
        "dflash": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-Dflash2",
        "spec": 7,
        "cards": "0,1",
        "ctx": 8192,
        "env": {"B70_QWEN35_VISION_MAX_TOKENS": "2048"},
    },
    "ornith-1.5-35b-a3b-tp2": {
        "label": "2× Ornith-1.5-35B-A3B Q4_K_M + MTP",
        "arch": "qwen35moe",
        "model": "/media/steve/extended-ssd/llm-models/migrated-bench/Ornith-1.5-35B-Q4_K_M.gguf",
        "vision": "/media/steve/extended-ssd/llm-models/migrated-bench/mmproj-Ornith-1.5-35B-BF16.gguf",
        "mtp": 2,
        "cards": "0,1",
        "ctx": 8192,
        "env": {"B70_QWEN35_VISION_MAX_TOKENS": "2048"},
    },
    "lfm2-vl-1.6b-q8": {
        "label": "LFM2-VL-1.6B (Q8_0)",
        "arch": "lfm2",
        "model": "/media/steve/extended-ssd/llm-models/canary-bench/LFM2-VL-1.6B-GGUF/LFM2-VL-1.6B-Q8_0.gguf",
        "vision": "/media/steve/extended-ssd/llm-models/canary-bench/LFM2-VL-1.6B-GGUF/mmproj-LFM2-VL-1.6B-F16.gguf",
        "cards": "4",
        "ctx": 8192,
        "env": {"B70_LFM2_VISION_MAX_TOKENS": "1024"},
    },
    "lfm2-vl-1.6b-q2k": {
        "label": "LFM2-VL-1.6B (Q2_K)",
        "arch": "lfm2",
        "model": "/media/steve/extended-ssd/llm-models/canary-bench/LFM2-VL-1.6B-GGUF/LiquidAI_LFM2-VL-1.6B-Q2_K.gguf",
        "vision": "/media/steve/extended-ssd/llm-models/canary-bench/LFM2-VL-1.6B-GGUF/mmproj-LFM2-VL-1.6B-F16.gguf",
        "cards": "4",
        "ctx": 8192,
        "env": {"B70_LFM2_VISION_MAX_TOKENS": "1024"},
    },
    "muse-glimmer-1.5-tp1": {
        "label": "1× Muse Glimmer 1.5 30B Q4_K + DFlash-2 (Balanced)",
        "arch": "muse-glimmer",
        "model": "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "vision": "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "draft": "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "mode": "balanced",
        "cards": "0",
        "ctx": 16384,
        "env": {"B70_MUSE_VISION_MAX_TOKENS": "4096"},
    },
    "muse-glimmer-1.5-tp4": {
        "label": "4× Muse Glimmer 1.5 30B Q4_K + DFlash-2 (Balanced)",
        "arch": "muse-glimmer",
        "model": "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "vision": "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "draft": "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "mode": "balanced",
        "cards": "0,1,2,3",
        "ctx": 16384,
        "env": {"B70_MUSE_VISION_MAX_TOKENS": "4096"},
    },
    "minicpm-o-5.5": {
        "label": "MiniCPM-o 5.5 (Q4_K_M, 1x B70)",
        "arch": "qwen35moe",
        "vision_framing": "minicpmo5",
        "model": "/mnt/fast-ai/llm-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf",
        "vision": "/mnt/fast-ai/llm-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-vision-F16.gguf",
        "kv": "f16",
        "mode": "balanced",
        "max_slice_nums": MINICPMO_DEFAULT_MAX_SLICE_NUMS,
        "cards": "4",
        "ctx": 8192,
        "env": {},
    },
    "qwen4-35b-a3b-helper": {
        "label": "Qwen4-35B-A3B + Qwen3.5-4B Vision Helper",
        "arch": "qwen4exp",
        "model": "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "vision": "",
        "vision_helper": "qwen3.5-4b",
        "cards": "0,1",
        "helper_card": "4",
        "ctx": 8192,
        "env": {},
    },
}


@dataclass
class ButtonTarget:
    label: str
    bbox_px: list[int]
    center_px: list[int]
    bbox_norm1000: list[int]
    center_norm1000: list[int]


@dataclass
class StageTimerBreakdown:
    """Canonical E2E vision -> Thinker stage timers in ms (None when unexposed; never fabricated)."""
    decode_ms: float | None = None
    sha256_client_ms: float | None = None
    sha256_rgb_ms: float | None = None
    ipc_tempfile_ms: float | None = None
    shm_publish_ms: float | None = None
    pil_bicubic_resize_slice_norm_ms: float | None = None
    patchify_hwc_ms: float | None = None
    index_upload_ms: float | None = None
    vit_gpu_ms: float | None = None
    d2h_h2d_handoff_ms: float | None = None
    registration_ms: float | None = None
    thinker_prefill_chunks_ms: float | None = None
    arrival_to_fed_ms: float | None = None
    arrival_to_first_token_ms: float | None = None
    arrival_to_done_ms: float | None = None
    thinker_prefill_chunk_list_ms: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            k: (round(float(getattr(self, k)), 4) if getattr(self, k) is not None else None)
            for k in STAGE_TIMER_KEYS
        }
        out["thinker_prefill_chunk_list_ms"] = (
            [round(float(x), 4) for x in self.thinker_prefill_chunk_list_ms]
            if self.thinker_prefill_chunk_list_ms is not None else None
        )
        return out


@dataclass
class TestCaseImage:
    case_id: str
    width: int
    height: int
    rgb_path: Path
    image_path: Path
    mime_type: str
    sha256_rgb: str
    prompt: str
    expected_tokens: list[str]
    reference_text: str
    table_cells: dict[str, str] = field(default_factory=dict)
    buttons: list[ButtonTarget] = field(default_factory=list)
    target_button: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "width": self.width,
            "height": self.height,
            "rgb_path": str(self.rgb_path),
            "image_path": str(self.image_path),
            "mime_type": self.mime_type,
            "sha256_rgb": self.sha256_rgb,
            "prompt": self.prompt,
            "expected_tokens": self.expected_tokens,
            "table_cells": self.table_cells,
            "target_button": self.target_button,
            "buttons": [asdict(b) for b in self.buttons],
        }


# --------------------------------------------------------------------------- image generation

def resolve_image_workdir(workdir: Path | None = None) -> Path:
    """Pick /dev/shm when writable for zero-flush RGB handoff, else tempfile dir."""
    if workdir is not None:
        workdir.mkdir(parents=True, exist_ok=True)
        return workdir
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        d = shm / "arcane_vision_bench"
        d.mkdir(parents=True, exist_ok=True)
        return d
    d = Path(tempfile.gettempdir()) / "arcane_vision_bench"
    d.mkdir(parents=True, exist_ok=True)
    return d


class _PureRgbCanvas:
    """Zero-dependency RGB raster canvas with bitmap font rendering for PPM P6 fallback."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (255, 255, 255)):
        self.width = width
        self.height = height
        row = bytes(bg) * width
        self.buf = bytearray(row * height)

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        cx0 = max(0, min(self.width, x0))
        cx1 = max(0, min(self.width, x1))
        cy0 = max(0, min(self.height, y0))
        cy1 = max(0, min(self.height, y1))
        if cx1 <= cx0 or cy1 <= cy0:
            return
        span = bytes(color) * (cx1 - cx0)
        stride = self.width * 3
        row_bytes = len(span)
        for y in range(cy0, cy1):
            off = y * stride + cx0 * 3
            self.buf[off:off + row_bytes] = span

    def stroke_rect(self, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], width: int = 2) -> None:
        self.fill_rect(x0, y0, x1, y0 + width, color)
        self.fill_rect(x0, y1 - width, x1, y1, color)
        self.fill_rect(x0, y0, x0 + width, y1, color)
        self.fill_rect(x1 - width, y0, x1, y1, color)

    def draw_text(self, x: int, y: int, text: str, color: tuple[int, int, int], scale: int = 2) -> None:
        cursor_x = x
        adv = 6 * scale
        for ch in text:
            glyph = _BITMAP_5X7.get(ch) or _BITMAP_5X7.get(ch.upper())
            if glyph is None:
                cursor_x += adv
                continue
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        px = cursor_x + gx * scale
                        py = y + gy * scale
                        self.fill_rect(px, py, px + scale, py + scale, color)
            cursor_x += adv

    def set_pixel(self, x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            off = (y * self.width + x) * 3
            self.buf[off:off + 3] = bytes(color)

    def to_rgb_bytes(self) -> bytes:
        return bytes(self.buf)

    def to_ppm_bytes(self) -> bytes:
        header = f"P6\n{self.width} {self.height}\n255\n".encode("ascii")
        return header + self.buf


def _load_pil_font(candidates: tuple[str, ...], size: int):
    from PIL import ImageFont
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _apply_nonce_pixel(rgb: bytearray, w: int, h: int, nonce: int) -> None:
    """Flip the bottom-right pixel deterministically when nonce > 0 to create unique SHA-256 frames."""
    if nonce <= 0 or w <= 0 or h <= 0:
        return
    off = ((h - 1) * w + (w - 1)) * 3
    rgb[off] = (rgb[off] + nonce * 37) & 0xFF
    rgb[off + 1] = (rgb[off + 1] + nonce * 73) & 0xFF
    rgb[off + 2] = (rgb[off + 2] + nonce * 19) & 0xFF


def _build_ocr_512_spec() -> dict[str, Any]:
    lines = [
        ("ARCANE COMPUTE INVOICE & KERNEL RECEIPT", True),
        ("Invoice ID: INV-2026-8472", True),
        ("Issued: 2026-12-11   Target: Intel Arc Pro B70", False),
        ("Item 1: Xe2 XMX DPAS ViT GEMM   $891.50", False),
        ("Item 2: SLM FA2 Attention Kernel $500.00", False),
        ("Total: $1,391.50", True),
        ("Kernel Signature:", True),
        ("compute_dpas_tile(M=64, K=4304)", True),
        ("Status: VERIFIED_PASS  CRC32: 0x8F41C209", False),
    ]
    return {
        "lines": lines,
        "expected": ["INV-2026-8472", "$1,391.50", "compute_dpas_tile(M=64, K=4304)"],
        "reference": "INV-2026-8472 $1,391.50 compute_dpas_tile(M=64, K=4304)",
        "prompt": (
            "Read the image carefully and transcribe verbatim: "
            "(1) the Invoice ID, (2) the Total amount, and (3) the Kernel Signature function call."
        ),
    }


def _build_table_1024_spec() -> dict[str, Any]:
    headers = ["Model", "Prefill tok/s", "Decode tok/s", "ViT img/s"]
    rows = [
        ["Qwen4-35B-A3B", "1420.5", "473.4", "38.2"],
        ["Inkling-2-Mini", "1890.0", "592.3", "61.5"],
        ["Qwen3.8-27B", "4833.0", "148.6", "29.4"],
        ["Qwen3.5-4B", "3210.8", "107.4", "94.8"],
    ]
    pipeline = ["RGB Frame", "ViT XMX DPAS", "SLM FA2", "Merger", "3D M-RoPE", "LLM Decode"]
    return {
        "headers": headers,
        "rows": rows,
        "pipeline": pipeline,
        "expected": ["473.4", "592.3", "4833.0", "107.4"],
        "table_cells": {
            "473.4": "Qwen4-35B-A3B",
            "592.3": "Inkling-2-Mini",
            "4833.0": "Qwen3.8-27B",
            "107.4": "Qwen3.5-4B",
        },
        "reference": "Qwen4-35B-A3B 473.4 Inkling-2-Mini 592.3 Qwen3.8-27B 4833.0 Qwen3.5-4B 107.4",
        "prompt": (
            "Extract the numeric values from the 4-column benchmark table for "
            "Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8-27B, and Qwen3.5-4B, "
            "specifically including 473.4, 592.3, 4833.0, and 107.4, and list the block diagram stages."
        ),
    }


def _build_browser_1080p_spec() -> dict[str, Any]:
    # Put "Deploy Model" at x=[1230..1450], y=[710..770] so pixel center (1340, 740) > 1000
    # and normalized [0..1000] center is (698, 685) — unambiguous even in auto coord_space.
    button_defs = [
        ("Deploy Model", [1230, 710, 1450, 770], (22, 119, 255), (255, 255, 255)),
        ("Run Benchmark", [980, 710, 1200, 770], (44, 160, 44), (255, 255, 255)),
        ("Cancel", [730, 710, 950, 770], (235, 238, 243), (26, 26, 26)),
        ("Inspect Logs", [50, 320, 260, 372], (243, 245, 248), (26, 26, 26)),
        ("Save Preset", [50, 396, 260, 448], (243, 245, 248), (26, 26, 26)),
        ("Reset KV", [50, 472, 260, 524], (254, 242, 242), (185, 28, 28)),
    ]
    buttons: list[ButtonTarget] = []
    for label, box, _, _ in button_defs:
        cx = (box[0] + box[2]) // 2
        cy = (box[1] + box[3]) // 2
        buttons.append(ButtonTarget(
            label=label,
            bbox_px=box,
            center_px=[cx, cy],
            bbox_norm1000=[round(box[0] * 1000 / 1920), round(box[1] * 1000 / 1080),
                           round(box[2] * 1000 / 1920), round(box[3] * 1000 / 1080)],
            center_norm1000=[round(cx * 1000 / 1920), round(cy * 1000 / 1080)],
        ))
    return {
        "url": "https://neural.download/arcane",
        "tabs": ["Arcane Control Panel", "Model Registry", "Vision Bench"],
        "sidebar": ["Overview", "Deployments", "Benchmarks"],
        "modal_title": "Deploy Inference Endpoint",
        "fields": [
            ("Model Checkpoint", "Qwen3.8-27B-Q4_K_M"),
            ("Vision Projector", "mmproj-BF16.gguf"),
            ("Context / Vision Max", "ctx=8192  vision_max_tokens=2048"),
        ],
        "toast": "Status: Ready on Intel Arc Pro B70 (TP=2, XMX DPAS active)",
        "button_defs": button_defs,
        "buttons": buttons,
        "target_button": "Deploy Model",
        "expected": ["https://neural.download/arcane", "Deploy Model"],
        "reference": "https://neural.download/arcane Deploy Model",
        "prompt": (
            "Read the URL in the browser omnibox and return JSON with the exact URL and the "
            "center coordinates [x, y] in 1920x1080 pixels (or [0..1000] normalized) to click "
            "the \"Deploy Model\" button: {\"url\": \"...\", \"x\": <int>, \"y\": <int>}."
        ),
    }


def _build_minicpmo_1080p_spec() -> dict[str, Any]:
    """MiniCPM-o 5.5 1920x1080 (1080p) full-detail browser + telemetry screen."""
    spec = _build_browser_1080p_spec()
    spec["url"] = "https://neural.download/minicpmo55"
    spec["modal_title"] = "MiniCPM-o 5.5 Live Vision Endpoint"
    spec["fields"] = [
        ("Model Checkpoint", "MiniCPM-o-5_5-Q4_K_M.gguf (1x B70)"),
        ("Vision Tower", "MiniCPM-o-5_5-vision-F16.gguf (minicpmo5)"),
        ("Resolution / Slices", "MINICPMO55-1080P  RES-1920X1080  SLICE-MAX-9"),
    ]
    spec["toast"] = "Status: MiniCPM-o 5.5 Ready (1920x1080 full-detail, max_slice_nums=9)"
    spec["expected"] = ["https://neural.download/minicpmo55", "MINICPMO55-1080P", "Deploy Model"]
    spec["reference"] = "https://neural.download/minicpmo55 MINICPMO55-1080P Deploy Model"
    spec["prompt"] = (
        "Read the omnibox URL and the MINICPMO55-1080P resolution tag, and return JSON with "
        "the URL and click coordinates [x, y] for the \"Deploy Model\" button."
    )
    return spec


def _build_minicpmo_720p_spec() -> dict[str, Any]:
    """MiniCPM-o 5.5 1280x720 (720p) live stream telemetry panel."""
    lines = [
        ("MINICPM-O 5.5 LIVE STREAM MONITOR (720P)", True),
        ("Stream ID: MINICPMO55-720P", True),
        ("Resolution: RES-1280X720   Max Slices: 9", False),
        ("Encoder: MiniCPM-o-5_5-vision-F16 (SigLIP+Merger)", False),
        ("Target Metric: RAW-FRAME-E2E-FPS", True),
        ("Checksum: CRC-720P-4A9E", True),
    ]
    return {
        "lines": lines,
        "expected": ["MINICPMO55-720P", "RES-1280X720", "CRC-720P-4A9E"],
        "reference": "MINICPMO55-720P RES-1280X720 CRC-720P-4A9E",
        "prompt": (
            "Read the 720p telemetry monitor and transcribe verbatim the Stream ID, "
            "Resolution code, and Checksum."
        ),
    }


def _build_minicpmo_896x896_spec() -> dict[str, Any]:
    """MiniCPM-o 5.5 896x896 (HD) 2x2 high-detail tile chart."""
    headers = ["Tile", "Grid", "Tokens", "Tag"]
    rows = [
        ["HD-TILE-A1", "448x448", "64", "896X896-HD"],
        ["HD-TILE-B2", "448x448", "64", "CRC-9F14"],
        ["HD-TILE-C3", "448x448", "64", "SLICE-2X2"],
        ["HD-TILE-D4", "448x448", "64", "FULL-DETAIL"],
    ]
    return {
        "headers": headers,
        "rows": rows,
        "expected": ["HD-TILE-A1", "HD-TILE-B2", "896X896-HD", "CRC-9F14"],
        "table_cells": {
            "896X896-HD": "HD-TILE-A1",
            "CRC-9F14": "HD-TILE-B2",
        },
        "reference": "HD-TILE-A1 896X896-HD HD-TILE-B2 CRC-9F14",
        "prompt": (
            "Read the 896x896 HD tile table and extract the Tile IDs and Tags for "
            "HD-TILE-A1 and HD-TILE-B2 verbatim."
        ),
    }


def _build_minicpmo_448x448_spec() -> dict[str, Any]:
    """MiniCPM-o 5.5 448x448 (SD) single-overview receipt (0 slices, chunks=64)."""
    lines = [
        ("MINICPM-O 5.5 SD OVERVIEW", True),
        ("Case: MINICPMO55-SD", True),
        ("Size: 448X448-OVERVIEW", True),
        ("Slices: 0  Chunks: CHUNKS-64", True),
        ("Scope: FRESH_FULL_DETAIL", False),
    ]
    return {
        "lines": lines,
        "expected": ["MINICPMO55-SD", "448X448-OVERVIEW", "CHUNKS-64"],
        "reference": "MINICPMO55-SD 448X448-OVERVIEW CHUNKS-64",
        "prompt": (
            "Transcribe verbatim the Case ID, Size label, and Chunks tag from the 448x448 SD card."
        ),
    }


def _build_vis_896_spec() -> dict[str, Any]:
    """MiniCPM-o 5.5 896x672 Stage 4A parity anchor (overview + 2x2 slices, chunks=63,63,63,63,63)."""
    quads = [
        ("QUAD-NW-01", "VIS-896-ANCHOR", (24, 58, 112)),
        ("QUAD-NE-02", "STAGE4A-896X672", (22, 101, 52)),
        ("QUAD-SW-03", "CHUNKS-5X63", (146, 64, 14)),
        ("QUAD-SE-04", "PARITY-315TOK", (88, 28, 135)),
    ]
    return {
        "quads": quads,
        "expected": ["VIS-896-ANCHOR", "STAGE4A-896X672", "QUAD-NW-01", "QUAD-SE-04"],
        "reference": "VIS-896-ANCHOR STAGE4A-896X672 QUAD-NW-01 QUAD-SE-04",
        "prompt": (
            "Read the four color-coded quadrants of this 896x672 Stage 4A parity anchor image "
            "and list the quadrant IDs and anchor labels verbatim."
        ),
    }


_CASE_SPECS: dict[str, tuple[int, int, Callable[[], dict[str, Any]]]] = {
    "ocr_512": (512, 512, _build_ocr_512_spec),
    "table_1024": (1024, 1024, _build_table_1024_spec),
    "browser_1080p": (1920, 1080, _build_browser_1080p_spec),
    "minicpmo_1080p": (1920, 1080, _build_minicpmo_1080p_spec),
    "minicpmo_720p": (1280, 720, _build_minicpmo_720p_spec),
    "minicpmo_896x896": (896, 896, _build_minicpmo_896x896_spec),
    "minicpmo_448x448": (448, 448, _build_minicpmo_448x448_spec),
    "vis_896": (896, 672, _build_vis_896_spec),
}


def _render_case_pil(case_id: str, w: int, h: int, spec: dict[str, Any]) -> tuple[bytes, bytes]:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    if case_id in ("ocr_512", "minicpmo_448x448", "minicpmo_720p"):
        margin = 16 if w <= 512 else 32
        hdr_h = 60 if w <= 512 else 88
        draw.rectangle([margin, margin, w - margin, h - margin], fill=(250, 251, 253), outline=(30, 41, 59), width=3)
        draw.rectangle([margin, margin, w - margin, margin + hdr_h], fill=(22, 33, 52))
        f_title = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 16 if w <= 512 else 28)
        f_bold = _load_pil_font(FONT_MONO_CANDIDATES, 19 if w <= 512 else 28)
        f_reg = _load_pil_font(FONT_MONO_CANDIDATES, 16 if w <= 512 else 22)
        draw.text((margin + 12, margin + 20), spec["lines"][0][0], fill=(255, 255, 255), font=f_title)
        y = margin + hdr_h + 24
        step_b = 44 if w <= 512 else 68
        step_r = 38 if w <= 512 else 56
        for line, bold in spec["lines"][1:]:
            if line.startswith("Total:"):
                draw.line([margin + 14, y - 8, w - margin - 14, y - 8], fill=(180, 190, 205), width=2)
            font = f_bold if bold else f_reg
            color = (15, 23, 42) if bold else (51, 65, 85)
            draw.text((margin + 14, y), line, fill=color, font=font)
            y += step_b if bold else step_r
        if case_id == "minicpmo_720p":
            bar_y = h - 140
            palette = [(31, 119, 180), (44, 160, 44), (255, 127, 14), (107, 76, 154)]
            labels = ("VIT-ONLY", "RAW-E2E", "COMMITTED", "SLICE-9")
            bw = (w - 2 * margin - 60) // 4
            for i, (col, lbl) in enumerate(zip(palette, labels)):
                x0 = margin + 12 + i * (bw + 12)
                draw.rounded_rectangle([x0, bar_y, x0 + bw, bar_y + 76], radius=10, fill=col)
                draw.text((x0 + 20, bar_y + 24), lbl, fill=(255, 255, 255), font=f_reg)
    elif case_id == "table_1024":
        f_hdr = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 32)
        f_th = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 22)
        f_td = _load_pil_font(FONT_MONO_CANDIDATES, 22)
        f_blk = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 15)
        draw.text((48, 36), "Arcane Wave-16N Multimodal Benchmark Matrix", fill=(18, 24, 38), font=f_hdr)
        tx0, ty0, row_h = 48, 112, 84
        col_w = [280, 210, 210, 228]
        # Header
        cx = tx0
        for label, cw in zip(spec["headers"], col_w):
            draw.rectangle([cx, ty0, cx + cw, ty0 + row_h], fill=(28, 42, 68), outline=(203, 213, 225), width=2)
            draw.text((cx + 16, ty0 + 28), label, fill=(255, 255, 255), font=f_th)
            cx += cw
        # Rows
        for ri, row in enumerate(spec["rows"]):
            ry = ty0 + (ri + 1) * row_h
            cx = tx0
            bg = (248, 250, 252) if ri % 2 == 0 else (255, 255, 255)
            for ci, (cell, cw) in enumerate(zip(row, col_w)):
                draw.rectangle([cx, ry, cx + cw, ry + row_h], fill=bg, outline=(148, 163, 184), width=2)
                font = f_th if ci == 0 else f_td
                draw.text((cx + 16, ry + 28), cell, fill=(15, 23, 42), font=font)
                cx += cw
        # Architecture block diagram below table
        draw.text((48, 595), "End-to-End Zero-PCIe Vision Pipeline", fill=(30, 41, 59), font=f_th)
        stages = spec["pipeline"]
        bx, by, bw, bh, gap = 48, 660, 140, 108, 18
        palette = [(31, 119, 180), (44, 160, 44), (44, 160, 44), (255, 127, 14), (107, 76, 154), (28, 42, 68)]
        for idx, (st, col) in enumerate(zip(stages, palette)):
            x0 = bx + idx * (bw + gap)
            draw.rounded_rectangle([x0, by, x0 + bw, by + bh], radius=10, fill=col)
            tb = draw.textbbox((0, 0), st, font=f_blk)
            tx = x0 + (bw - (tb[2] - tb[0])) // 2
            ty = by + (bh - (tb[3] - tb[1])) // 2
            draw.text((tx, ty), st, fill=(255, 255, 255), font=f_blk)
            if idx + 1 < len(stages):
                ax0, ay = x0 + bw, by + bh // 2
                draw.line([ax0 + 2, ay, ax0 + gap - 2, ay], fill=(71, 85, 105), width=4)
        draw.rectangle([48, 825, w - 48, 955], fill=(241, 245, 249), outline=(148, 163, 184), width=2)
        draw.text((70, 848), "Key Values: Qwen4-35B-A3B = 473.4  |  Inkling-2-Mini = 592.3", fill=(15, 23, 42), font=f_td)
        draw.text((70, 892), "            Qwen3.8-27B   = 4833.0 |  Qwen3.5-4B     = 107.4", fill=(15, 23, 42), font=f_td)
    elif case_id == "minicpmo_896x896":
        f_hdr = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 28)
        f_th = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 20)
        f_td = _load_pil_font(FONT_MONO_CANDIDATES, 20)
        draw.text((36, 28), "MiniCPM-o 5.5 896x896 HD Tile Matrix", fill=(18, 24, 38), font=f_hdr)
        tx0, ty0, row_h = 36, 96, 76
        col_w = [230, 170, 150, 274]
        cx = tx0
        for label, cw in zip(spec["headers"], col_w):
            draw.rectangle([cx, ty0, cx + cw, ty0 + row_h], fill=(28, 42, 68), outline=(203, 213, 225), width=2)
            draw.text((cx + 14, ty0 + 24), label, fill=(255, 255, 255), font=f_th)
            cx += cw
        for ri, row in enumerate(spec["rows"]):
            ry = ty0 + (ri + 1) * row_h
            cx = tx0
            bg = (248, 250, 252) if ri % 2 == 0 else (255, 255, 255)
            for ci, (cell, cw) in enumerate(zip(row, col_w)):
                draw.rectangle([cx, ry, cx + cw, ry + row_h], fill=bg, outline=(148, 163, 184), width=2)
                draw.text((cx + 14, ry + 24), cell, fill=(15, 23, 42), font=f_th if ci == 0 else f_td)
                cx += cw
        # 2x2 color visual tiles in lower half
        colors = [(31, 119, 180), (44, 160, 44), (255, 127, 14), (107, 76, 154)]
        for idx, (row, col) in enumerate(zip(spec["rows"], colors)):
            gx, gy = idx % 2, idx // 2
            x0, y0 = 36 + gx * 420, 512 + gy * 176
            draw.rounded_rectangle([x0, y0, x0 + 404, y0 + 156], radius=12, fill=col)
            draw.text((x0 + 24, y0 + 36), row[0], fill=(255, 255, 255), font=f_hdr)
            draw.text((x0 + 24, y0 + 92), row[3], fill=(241, 245, 249), font=f_td)
    elif case_id == "vis_896":
        f_title = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 26)
        f_mono = _load_pil_font(FONT_MONO_CANDIDATES, 22)
        hw, hh = w // 2, h // 2
        for idx, (qid, tag, col) in enumerate(spec["quads"]):
            gx, gy = idx % 2, idx // 2
            x0, y0 = gx * hw, gy * hh
            draw.rectangle([x0 + 12, y0 + 12, x0 + hw - 12, y0 + hh - 12], fill=col, outline=(255, 255, 255), width=4)
            draw.text((x0 + 36, y0 + 92), qid, fill=(255, 255, 255), font=f_title)
            draw.text((x0 + 36, y0 + 152), tag, fill=(226, 232, 240), font=f_mono)
    elif case_id in ("browser_1080p", "minicpmo_1080p"):
        f_ui = _load_pil_font(FONT_SANS_CANDIDATES, 22)
        f_ui_bold = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 24)
        f_title = _load_pil_font(FONT_SANS_BOLD_CANDIDATES, 32)
        f_url = _load_pil_font(FONT_MONO_CANDIDATES, 22)
        f_small = _load_pil_font(FONT_SANS_CANDIDATES, 16)
        # Browser chrome
        draw.rectangle([0, 0, w, 58], fill=(222, 225, 230))
        tx = 20
        for idx, tab in enumerate(spec["tabs"]):
            fill = (255, 255, 255) if idx == 0 else (206, 211, 218)
            draw.rounded_rectangle([tx, 10, tx + 290, 58], radius=8, fill=fill)
            draw.text((tx + 18, 22), tab, fill=(26, 26, 26), font=f_ui)
            tx += 302
        # Omnibox bar
        draw.rectangle([0, 58, w, 124], fill=(255, 255, 255), outline=(218, 220, 224), width=2)
        draw.rounded_rectangle([180, 70, w - 180, 112], radius=18, fill=(241, 243, 244), outline=(189, 193, 198), width=2)
        draw.text((210, 79), spec["url"], fill=(32, 33, 36), font=f_url)
        # Sidebar
        draw.rectangle([0, 124, 310, h], fill=(248, 249, 251), outline=(218, 220, 224), width=2)
        draw.text((50, 158), "ARCANE CONSOLE", fill=(30, 41, 59), font=f_ui_bold)
        sy = 212
        for item in spec["sidebar"]:
            draw.text((50, sy), item, fill=(71, 85, 105), font=f_ui)
            sy += 34
        # Main modal card
        draw.rounded_rectangle([380, 190, 1560, 840], radius=14, fill=(255, 255, 255), outline=(203, 213, 225), width=3)
        draw.text((430, 230), spec["modal_title"], fill=(15, 23, 42), font=f_title)
        draw.line([430, 286, 1510, 286], fill=(226, 232, 240), width=2)
        fy = 320
        for label, val in spec["fields"]:
            draw.text((430, fy), label, fill=(71, 85, 105), font=f_ui)
            draw.rounded_rectangle([430, fy + 34, 1510, fy + 86], radius=8, fill=(248, 250, 252), outline=(148, 163, 184), width=2)
            draw.text((450, fy + 48), val, fill=(15, 23, 42), font=f_url)
            fy += 116
        # Buttons
        for label, box, bg_col, fg_col in spec["button_defs"]:
            draw.rounded_rectangle(box, radius=8, fill=bg_col, outline=(148, 163, 184) if bg_col[0] > 200 else bg_col, width=2)
            tb = draw.textbbox((0, 0), label, font=f_ui_bold)
            tx = box[0] + ((box[2] - box[0]) - (tb[2] - tb[0])) // 2
            ty = box[1] + ((box[3] - box[1]) - (tb[3] - tb[1])) // 2 - 2
            draw.text((tx, ty), label, fill=fg_col, font=f_ui_bold)
        # Status toast
        draw.rounded_rectangle([380, 920, 1280, 976], radius=8, fill=(236, 253, 245), outline=(16, 185, 129), width=2)
        draw.text((406, 938), spec["toast"], fill=(6, 95, 70), font=f_small)
    else:
        raise ValueError(f"unknown case_id: {case_id}")

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return img.tobytes(), buf.getvalue()


def _render_case_pure(case_id: str, w: int, h: int, spec: dict[str, Any]) -> tuple[bytes, bytes]:
    c = _PureRgbCanvas(w, h, bg=(255, 255, 255))
    if case_id in ("ocr_512", "minicpmo_448x448", "minicpmo_720p"):
        margin = 12 if w <= 512 else 28
        hdr_h = 56 if w <= 512 else 76
        scale = 2 if w <= 512 else 3
        c.stroke_rect(margin, margin, w - margin, h - margin, (30, 41, 59), width=3)
        c.fill_rect(margin, margin, w - margin, margin + hdr_h, (22, 33, 52))
        c.draw_text(margin + 12, margin + 18, spec["lines"][0][0][:34], (255, 255, 255), scale=scale)
        y = margin + hdr_h + 24
        for line, bold in spec["lines"][1:]:
            c.draw_text(margin + 12, y, line[:42], (15, 23, 42) if bold else (60, 72, 90), scale=scale)
            y += 42 if w <= 512 else 64
    elif case_id in ("table_1024", "minicpmo_896x896"):
        c.draw_text(40, 36, "ARCANE BENCHMARK TABLE" if case_id == "table_1024" else "MINICPMO 896X896 HD", (18, 24, 38), scale=3)
        tx0, ty0, row_h = 36, 100, 76
        col_w = [260, 190, 180, 200] if case_id == "minicpmo_896x896" else [280, 210, 210, 220]
        cx = tx0
        for label, cw in zip(spec["headers"], col_w):
            c.fill_rect(cx, ty0, cx + cw, ty0 + row_h, (28, 42, 68))
            c.stroke_rect(cx, ty0, cx + cw, ty0 + row_h, (203, 213, 225), width=2)
            c.draw_text(cx + 10, ty0 + 24, label[:14], (255, 255, 255), scale=2)
            cx += cw
        for ri, row in enumerate(spec["rows"]):
            ry = ty0 + (ri + 1) * row_h
            cx = tx0
            for cell, cw in zip(row, col_w):
                c.fill_rect(cx, ry, cx + cw, ry + row_h, (248, 250, 252))
                c.stroke_rect(cx, ry, cx + cw, ry + row_h, (148, 163, 184), width=2)
                c.draw_text(cx + 10, ry + 24, cell[:14], (15, 23, 42), scale=2)
                cx += cw
        if case_id == "table_1024":
            for idx, st in enumerate(spec["pipeline"]):
                x0 = 40 + idx * 155
                c.fill_rect(x0, 620, x0 + 138, 720, (31, 119, 180))
                c.draw_text(x0 + 8, 660, st[:10], (255, 255, 255), scale=2)
        else:
            colors = [(31, 119, 180), (44, 160, 44), (255, 127, 14), (107, 76, 154)]
            for idx, (row, col) in enumerate(zip(spec["rows"], colors)):
                gx, gy = idx % 2, idx // 2
                x0, y0 = 36 + gx * 420, 512 + gy * 176
                c.fill_rect(x0, y0, x0 + 404, y0 + 156, col)
                c.draw_text(x0 + 20, y0 + 48, row[0], (255, 255, 255), scale=2)
                c.draw_text(x0 + 20, y0 + 96, row[3], (241, 245, 249), scale=2)
    elif case_id == "vis_896":
        hw, hh = w // 2, h // 2
        for idx, (qid, tag, col) in enumerate(spec["quads"]):
            gx, gy = idx % 2, idx // 2
            x0, y0 = gx * hw, gy * hh
            c.fill_rect(x0 + 10, y0 + 10, x0 + hw - 10, y0 + hh - 10, col)
            c.stroke_rect(x0 + 10, y0 + 10, x0 + hw - 10, y0 + hh - 10, (255, 255, 255), width=3)
            c.draw_text(x0 + 30, y0 + 96, qid, (255, 255, 255), scale=3)
            c.draw_text(x0 + 30, y0 + 160, tag, (226, 232, 240), scale=2)
    elif case_id in ("browser_1080p", "minicpmo_1080p"):
        c.fill_rect(0, 0, w, 58, (222, 225, 230))
        c.fill_rect(180, 70, w - 180, 112, (241, 243, 244))
        c.stroke_rect(180, 70, w - 180, 112, (189, 193, 198), width=2)
        c.draw_text(210, 82, spec["url"], (32, 33, 36), scale=2)
        c.fill_rect(0, 124, 310, h, (248, 249, 251))
        c.stroke_rect(380, 190, 1560, 840, (203, 213, 225), width=3)
        c.draw_text(430, 230, spec["modal_title"], (15, 23, 42), scale=3)
        for label, box, bg_col, fg_col in spec["button_defs"]:
            c.fill_rect(box[0], box[1], box[2], box[3], bg_col)
            c.stroke_rect(box[0], box[1], box[2], box[3], (100, 116, 139), width=2)
            c.draw_text(box[0] + 16, box[1] + 20, label, fg_col, scale=2)
        c.fill_rect(380, 920, 1280, 976, (236, 253, 245))
        c.draw_text(400, 940, spec["toast"], (6, 95, 70), scale=2)
    else:
        raise ValueError(f"unknown case_id: {case_id}")
    return c.to_rgb_bytes(), c.to_ppm_bytes()


def _decode_image_bytes(raw_bytes: bytes, mime_type: str, width: int, height: int) -> bytes:
    """Decode encoded PNG or P6 PPM image bytes back to raw RGB888 bytes."""
    expected = width * height * 3
    if mime_type == "image/x-portable-pixmap" or raw_bytes.startswith(b"P6\n"):
        # Parse P6 header: "P6\n<w> <h>\n255\n<rgb>"
        parts = raw_bytes.split(b"\n", 3)
        if len(parts) < 4:
            raise ValueError("Invalid P6 PPM image bytes")
        rgb = parts[3]
        if len(rgb) != expected:
            raise ValueError(f"Decoded PPM size {len(rgb)} != {expected}")
        return rgb
    from PIL import Image
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb_im = im.convert("RGB")
        if rgb_im.size != (width, height):
            raise ValueError(f"Decoded PNG size {rgb_im.size} != {(width, height)}")
        return rgb_im.tobytes()


def generate_test_image(
    case_id: str,
    workdir: Path | None = None,
    nonce: int = 0,
    tag: str = "",
) -> TestCaseImage:
    """Deterministically generate one synthetic vision benchmark image (.rgb + .png/.ppm)."""
    if case_id not in _CASE_SPECS:
        raise ValueError(f"Unknown benchmark case {case_id!r}; expected one of {tuple(_CASE_SPECS)}")
    w, h, builder = _CASE_SPECS[case_id]
    spec = builder()
    out_dir = resolve_image_workdir(workdir)
    suffix_tag = f"_{tag}" if tag else ""
    nonce_tag = f"_n{nonce}" if nonce else ""
    stem = f"{case_id}{suffix_tag}{nonce_tag}"

    used_pil = False
    try:
        from PIL import Image
        rgb_bytes, encoded_bytes = _render_case_pil(case_id, w, h, spec)
        ext = ".png"
        mime = "image/png"
        used_pil = True
    except ImportError:
        rgb_bytes, encoded_bytes = _render_case_pure(case_id, w, h, spec)
        ext = ".ppm"
        mime = "image/x-portable-pixmap"

    if nonce > 0:
        mut = bytearray(rgb_bytes)
        _apply_nonce_pixel(mut, w, h, nonce)
        rgb_bytes = bytes(mut)
        if used_pil:
            from PIL import Image
            buf = io.BytesIO()
            Image.frombytes("RGB", (w, h), rgb_bytes).save(buf, format="PNG", compress_level=1)
            encoded_bytes = buf.getvalue()
        else:
            encoded_bytes = f"P6\n{w} {h}\n255\n".encode("ascii") + rgb_bytes

    rgb_path = out_dir / f"{stem}.rgb"
    img_path = out_dir / f"{stem}{ext}"
    rgb_path.write_bytes(rgb_bytes)
    img_path.write_bytes(encoded_bytes)
    sha256_rgb = hashlib.sha256(rgb_bytes).hexdigest()

    return TestCaseImage(
        case_id=case_id,
        width=w,
        height=h,
        rgb_path=rgb_path,
        image_path=img_path,
        mime_type=mime,
        sha256_rgb=sha256_rgb,
        prompt=spec["prompt"],
        expected_tokens=spec["expected"],
        reference_text=spec["reference"],
        table_cells=spec.get("table_cells", {}),
        buttons=spec.get("buttons", []),
        target_button=spec.get("target_button"),
    )


def generate_test_suite(workdir: Path | None = None, cases: tuple[str, ...] = ("ocr_512", "table_1024", "browser_1080p")) -> list[TestCaseImage]:
    return [generate_test_image(cid, workdir=workdir) for cid in cases]


def _load_vision_fixtures_module() -> Any:
    """Load sibling `vision_fixtures.py` deterministically (works for both script and importlib execution)."""
    mod_name = "arcane_vision_fixtures"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    mod_path = Path(__file__).resolve().with_name("vision_fixtures.py")
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load vision_fixtures module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_vision_shm_ring_module() -> Any:
    """Load `arcane/serve/vision_shm_ring.py` deterministically (works for both script and importlib execution)."""
    for existing in ("arcane.serve.vision_shm_ring", "vision_shm_ring", "arcane_vision_shm_ring"):
        if existing in sys.modules:
            return sys.modules[existing]
    mod_path = REPO_ROOT / "arcane" / "serve" / "vision_shm_ring.py"
    spec = importlib.util.spec_from_file_location("arcane_vision_shm_ring", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load vision_shm_ring module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["arcane_vision_shm_ring"] = mod
    spec.loader.exec_module(mod)
    return mod


_CASE_TO_CANONICAL_RES: dict[str, str] = {
    "minicpmo_1080p": "1920x1080",
    "browser_1080p": "1920x1080",
    "minicpmo_720p": "1280x720",
    "minicpmo_896x896": "896x896",
    "minicpmo_448x448": "448x448",
    "vis_896": "896x672",
}


def generate_fixture_test_suite(
    fixture_preset: str,
    cases: tuple[str, ...] = MINICPMO_RESOLUTION_CASES,
    workdir: Path | None = None,
    *,
    seed: int = 0,
    n_frames: int = 8,
) -> list[TestCaseImage]:
    """Generate benchmark TestCaseImage entries from `vision_fixtures.py` for an opt-in `--fixture-preset`."""
    vf = _load_vision_fixtures_module()
    if fixture_preset not in vf.PRESETS:
        raise ValueError(f"Unknown --fixture-preset {fixture_preset!r}; expected one of {vf.PRESETS}")
    out_dir = resolve_image_workdir(workdir)
    built: list[TestCaseImage] = []
    for cid in cases:
        res_label = cid if cid in vf.CANONICAL_RESOLUTIONS else _CASE_TO_CANONICAL_RES.get(cid, "1920x1080")
        generated = vf.generate_fixture(fixture_preset, res_label, n_frames=n_frames, seed=seed)
        frame = generated.frames[0] if isinstance(generated, vf.VideoFixtureSequence) else generated
        stem = f"fixture_{fixture_preset}_{cid}_{frame.resolution_label}_s{seed}"
        rgb_path = out_dir / f"{stem}.rgb"
        ppm_path = out_dir / f"{stem}.ppm"
        rgb_path.write_bytes(frame.rgb_bytes)
        ppm_path.write_bytes(vf.write_ppm_bytes(frame.width, frame.height, frame.rgb_bytes))
        prompt = (
            f"Read and transcribe verbatim all visible tokens in this {fixture_preset} "
            f"{frame.resolution_label} benchmark fixture."
        )
        built.append(TestCaseImage(
            case_id=cid,
            width=frame.width,
            height=frame.height,
            rgb_path=rgb_path,
            image_path=ppm_path,
            mime_type="image/x-portable-pixmap",
            sha256_rgb=frame.sha256,
            prompt=prompt,
            expected_tokens=list(frame.expected_tokens),
            reference_text=" ".join(frame.expected_tokens),
        ))
    return built


# --------------------------------------------------------------------------- quality scoring

VIDEO_STEP_LABELS = ("STEP-1: INIT", "STEP-2: LOAD", "STEP-3: DPAS", "STEP-4: DONE")
VIDEO_PROMPT = ("These are consecutive frames of one video. List the step label shown in each frame, in order, "
                "and say which way the ball moves.")


@dataclass
class TestVideo:
    """Deterministic synthetic clip: per-frame step label + counter + a ball moving left to right."""

    n_frames: int
    width: int
    height: int
    labels: tuple[str, ...]
    frame_rgb_paths: list[Path]
    concat_rgb_path: Path
    prompt: str = VIDEO_PROMPT

    def to_metadata(self) -> dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "width": self.width,
            "height": self.height,
            "labels": list(self.labels),
            "concat_rgb_path": str(self.concat_rgb_path),
            "concat_rgb_bytes": self.n_frames * self.width * self.height * 3,
        }


def video_step_label(index: int) -> str:
    return VIDEO_STEP_LABELS[index] if index < len(VIDEO_STEP_LABELS) else f"STEP-{index + 1}: RUN"


def render_video_frame(index: int, n_frames: int, width: int = 512, height: int = 512) -> bytes:
    """One RGB8 frame: label text, big step counter, progress bar and a moving ball (pure Python, deterministic)."""
    canvas = _PureRgbCanvas(width, height, bg=(248, 248, 244))
    scale = max(2, min(5, (width - 48) // (6 * 13)))
    # Stagger per-frame label rows by >= 2 patches (32+ px) so kT=2 temporal pairs don't superimpose text at (24, 24).
    label_y = 24 + (index % 4) * max(36, scale * 9 + 16)
    canvas.draw_text(24, label_y, video_step_label(index), (12, 12, 16), scale=scale)
    canvas.draw_text(width - 24 - 6 * 8, label_y, str(index + 1), (200, 30, 30), scale=min(8, scale + 2))
    bar_y = height - 48
    canvas.stroke_rect(24, bar_y, width - 24, bar_y + 20, (40, 40, 40), width=2)
    canvas.fill_rect(26, bar_y + 2, 26 + (width - 52) * (index + 1) // max(1, n_frames), bar_y + 18, (30, 140, 60))
    radius = max(6, min(width, height) // 16)
    travel = width - 2 * radius - 96
    cx = radius + 24 + (travel * index // max(1, n_frames - 1) if n_frames > 1 else 0)
    cy = max(label_y + 48, height - 112)
    for dy in range(-radius, radius + 1):
        half = int((radius * radius - dy * dy) ** 0.5)
        canvas.fill_rect(cx - half, cy + dy, cx + half + 1, cy + dy + 1, (20, 70, 200))
    return canvas.to_rgb_bytes()


def generate_test_video(n_frames: int = 4, width: int = 512, height: int = 512,
                        workdir: Path | None = None, tag: str = "video") -> TestVideo:
    if n_frames < 1 or width < 64 or height < 64:
        raise ValueError("--video-frames needs >= 1 frame of at least 64x64")
    root = resolve_image_workdir(workdir)
    frames = [render_video_frame(i, n_frames, width, height) for i in range(n_frames)]
    paths = []
    for i, rgb in enumerate(frames):
        path = root / f"{tag}_{n_frames}f_{width}x{height}_frame{i + 1}.rgb"
        path.write_bytes(rgb)
        paths.append(path)
    concat = root / f"{tag}_{n_frames}f_{width}x{height}.rgb"
    concat.write_bytes(b"".join(frames))
    return TestVideo(n_frames, width, height, tuple(video_step_label(i) for i in range(n_frames)), paths, concat)


def score_video_temporal(text: str, labels: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """Recall of the per-frame step labels and whether they appear in temporal order."""
    norm = _norm_ws(text).upper()
    positions = [norm.find(_norm_ws(label).upper()) for label in labels]
    found = [pos for pos in positions if pos >= 0]
    recall = len(found) / len(labels) if labels else 0.0
    return {
        "temporal_recall": round(recall, 4),
        "temporal_order_ok": len(found) == len(labels) and found == sorted(found),
        "temporal_hits": sum(1 for pos in positions if pos >= 0),
    }


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance in O(min(len(a), len(b))) space."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def score_ocr(
    prediction: str,
    expected_tokens: list[str],
    reference_text: str | None = None,
) -> dict[str, Any]:
    """Score exact keyword recall and character error rate (CER)."""
    pred_norm = _norm_ws(prediction)
    matched: list[str] = []
    missing: list[str] = []
    for tok in expected_tokens:
        if tok in prediction or _norm_ws(tok) in pred_norm:
            matched.append(tok)
        else:
            missing.append(tok)
    recall = len(matched) / len(expected_tokens) if expected_tokens else 1.0

    ref = reference_text if reference_text is not None else " ".join(expected_tokens)
    ref_norm = _norm_ws(ref)
    if not ref_norm:
        cer = 0.0
    elif pred_norm == ref_norm:
        cer = 0.0
    else:
        # Also evaluate extracted-token CER when prediction wraps answers in prose.
        full_cer = levenshtein_distance(pred_norm, ref_norm) / len(ref_norm)
        if not missing and len(pred_norm) > len(ref_norm):
            # All required tokens matched inside verbose prose: score against matched token span.
            extracted = _norm_ws(" ".join(matched))
            tok_cer = levenshtein_distance(extracted, ref_norm) / len(ref_norm)
            cer = min(full_cer, tok_cer)
        else:
            cer = full_cer
    return {
        "ocr_recall": round(recall, 4),
        "matched_tokens": matched,
        "missing_tokens": missing,
        "cer": round(cer, 4),
        "exact_match": len(missing) == 0,
    }


def score_table_qa(
    prediction: str,
    expected_tokens: list[str],
    table_cells: dict[str, str] | None = None,
    reference_text: str | None = None,
) -> dict[str, Any]:
    """Score structured table extraction accuracy (cell value + optional row association)."""
    base = score_ocr(prediction, expected_tokens, reference_text=reference_text)
    if not table_cells:
        base["table_qa_accuracy"] = base["ocr_recall"]
        return base
    paired = 0
    for val, row_name in table_cells.items():
        if val in prediction and row_name.lower() in prediction.lower():
            paired += 1
    pair_acc = paired / len(table_cells)
    # Report numeric recall if row names weren't requested verbatim, or combined accuracy.
    base["table_cell_recall"] = base["ocr_recall"]
    base["table_row_paired_accuracy"] = round(pair_acc, 4)
    base["table_qa_accuracy"] = round(0.5 * base["ocr_recall"] + 0.5 * pair_acc if paired else base["ocr_recall"], 4)
    return base


def parse_ui_coordinates(
    prediction: str,
    width: int = 1920,
    height: int = 1080,
    coord_space: str = "auto",
) -> tuple[float, float] | None:
    """Extract (px, py) in image pixels from JSON, bbox, or coordinate text."""
    # Try JSON object extraction first.
    for m in re.finditer(r"\{[^{}]*\}", prediction, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "x" in obj and "y" in obj and isinstance(obj["x"], (int, float)) and isinstance(obj["y"], (int, float)):
                return _interpret_xy(float(obj["x"]), float(obj["y"]), width, height, coord_space, prediction)
            for k in ("center", "point", "click", "coords", "coordinates"):
                val = obj.get(k)
                if isinstance(val, (list, tuple)) and len(val) == 2 and all(isinstance(v, (int, float)) for v in val):
                    return _interpret_xy(float(val[0]), float(val[1]), width, height, coord_space, prediction)
            for k in ("bbox", "box", "rect"):
                val = obj.get(k)
                if isinstance(val, (list, tuple)) and len(val) == 4 and all(isinstance(v, (int, float)) for v in val):
                    cx = 0.5 * (float(val[0]) + float(val[2]))
                    cy = 0.5 * (float(val[1]) + float(val[3]))
                    return _interpret_xy(cx, cy, width, height, coord_space, prediction)

    # Check XML/point tag e.g. <point x="1340" y="740"> or x=..., y=...
    m_xy = re.search(r'x\s*[=:]\s*["\']?(\d+(?:\.\d+)?)["\']?[,;\s]+y\s*[=:]\s*["\']?(\d+(?:\.\d+)?)', prediction, re.I)
    if m_xy:
        return _interpret_xy(float(m_xy.group(1)), float(m_xy.group(2)), width, height, coord_space, prediction)

    # Check [x0, y0, x1, y1] bounding box.
    m_box = re.search(r"[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]", prediction)
    if m_box:
        x0, y0, x1, y1 = map(float, m_box.groups())
        return _interpret_xy(0.5 * (x0 + x1), 0.5 * (y0 + y1), width, height, coord_space, prediction)

    # Check [x, y] or (x, y).
    m_pt = re.search(r"[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]", prediction)
    if m_pt:
        return _interpret_xy(float(m_pt.group(1)), float(m_pt.group(2)), width, height, coord_space, prediction)
    return None


def _interpret_xy(
    x: float,
    y: float,
    width: int,
    height: int,
    coord_space: str,
    raw_text: str,
) -> tuple[float, float]:
    space = coord_space
    if space == "auto":
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and (x % 1.0 != 0.0 or y % 1.0 != 0.0):
            space = "norm1"
        elif x > 1000.0 or y > 1000.0:
            space = "pixel"
        elif re.search(r"\bnorm(?:alized)?\b|\[0\.\.1000\]|/1000\b", raw_text, re.I):
            space = "norm1000"
        else:
            space = "pixel"
    if space == "norm1":
        return (x * width, y * height)
    if space == "norm1000":
        return (x * width / 1000.0, y * height / 1000.0)
    return (x, y)


def score_ui_grounding(
    prediction: str,
    target_bbox_px: list[int] | tuple[int, int, int, int],
    width: int = 1920,
    height: int = 1080,
    tol_px: float = 15.0,
    tol_norm: float = 15.0,
    coord_space: str = "auto",
) -> dict[str, Any]:
    """Score UI button grounding against target pixel bounding box and center."""
    x0, y0, x1, y1 = target_bbox_px
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    parsed = parse_ui_coordinates(prediction, width=width, height=height, coord_space=coord_space)
    if parsed is None:
        return {
            "hit": False,
            "center_hit": False,
            "norm_hit": False,
            "box_hit": False,
            "pred_px": None,
            "target_px": [round(cx, 1), round(cy, 1)],
            "dist_px": None,
            "dist_norm1000": None,
            "hit_rate": 0.0,
        }
    px, py = parsed
    # If auto mode picked pixel when user clearly emitted norm1000 (or vice versa), preserve explicit mode;
    # in auto mode with x,y <= 1000, check whether norm1000 is much closer if ambiguous? No, keep deterministic!
    dx = px - cx
    dy = py - cy
    dist_px = math.hypot(dx, dy)
    dx_norm = abs(dx) * 1000.0 / width
    dy_norm = abs(dy) * 1000.0 / height
    dist_norm = math.hypot(dx_norm, dy_norm)
    center_hit = dist_px <= tol_px
    norm_hit = max(dx_norm, dy_norm) <= tol_norm
    box_hit = (x0 <= px <= x1) and (y0 <= py <= y1)
    return {
        "hit": center_hit,
        "center_hit": center_hit,
        "norm_hit": norm_hit,
        "box_hit": box_hit,
        "pred_px": [round(px, 1), round(py, 1)],
        "target_px": [round(cx, 1), round(cy, 1)],
        "dist_px": round(dist_px, 2),
        "dist_norm1000": round(dist_norm, 2),
        "hit_rate": 1.0 if center_hit else 0.0,
    }


# --------------------------------------------------------------------------- B70_PROF=1 parsing & #790 scope guards

_PROF_TAG_RE = re.compile(r"^\[B70_PROF:([^\]]+)\]\s*(.+)$")
_PROF_EVENT_RE = re.compile(r"^\[B70_PROF:([^\]]+)\]\s+(\S+)\s+bytes=(\d+)\s+gpu_us=([\d.]+)")
_PROF_ROW_RE = re.compile(
    r"^\[B70_PROF:([^:\]]+)\]\s+([A-Za-z0-9_.\-]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)
_PROF_KV_RE = re.compile(r"([A-Za-z0-9_.\-]+)=([A-Za-z0-9_.,+\-]+)")

_CANONICAL_STAGE_MAP: dict[str, str] = {
    "decode": "decode_ms",
    "decode_ms": "decode_ms",
    "sha256_client": "sha256_client_ms",
    "sha256_client_ms": "sha256_client_ms",
    "sha256_rgb": "sha256_rgb_ms",
    "sha256_rgb_ms": "sha256_rgb_ms",
    "ipc_tempfile": "ipc_tempfile_ms",
    "ipc_tempfile_ms": "ipc_tempfile_ms",
    "shm_publish": "shm_publish_ms",
    "shm_publish_ms": "shm_publish_ms",
    "pil_bicubic_resize_slice_norm": "pil_bicubic_resize_slice_norm_ms",
    "pil_bicubic_resize_slice_norm_ms": "pil_bicubic_resize_slice_norm_ms",
    "slice_and_preprocess": "pil_bicubic_resize_slice_norm_ms",
    "bicubic_resize": "pil_bicubic_resize_slice_norm_ms",
    "preprocess": "pil_bicubic_resize_slice_norm_ms",
    "vit_preprocess": "pil_bicubic_resize_slice_norm_ms",
    "patchify_hwc": "patchify_hwc_ms",
    "patchify_hwc_ms": "patchify_hwc_ms",
    "patchify": "patchify_hwc_ms",
    "index_upload": "index_upload_ms",
    "index_upload_ms": "index_upload_ms",
    "prepare_indices": "index_upload_ms",
    "pos_index_upload": "index_upload_ms",
    "vit_gpu": "vit_gpu_ms",
    "vit_gpu_ms": "vit_gpu_ms",
    "vit_forward": "vit_gpu_ms",
    "vit_matmul": "vit_gpu_ms",
    "vit_gemm": "vit_gpu_ms",
    "vit_ffn": "vit_gpu_ms",
    "vit_attn": "vit_gpu_ms",
    "vit_attention": "vit_gpu_ms",
    "vit_merger": "vit_gpu_ms",
    "d2h_h2d_handoff": "d2h_h2d_handoff_ms",
    "d2h_h2d_handoff_ms": "d2h_h2d_handoff_ms",
    "image_d2h": "d2h_h2d_handoff_ms",
    "image_h2d": "d2h_h2d_handoff_ms",
    "handoff": "d2h_h2d_handoff_ms",
    "registration": "registration_ms",
    "registration_ms": "registration_ms",
    "store_host_rows": "registration_ms",
    "picture_register": "registration_ms",
    "thinker_prefill_chunks": "thinker_prefill_chunks_ms",
    "thinker_prefill_chunks_ms": "thinker_prefill_chunks_ms",
    "thinker_prefill": "thinker_prefill_chunks_ms",
    "prefill_chunk": "thinker_prefill_chunks_ms",
    "arrival_to_fed": "arrival_to_fed_ms",
    "arrival_to_fed_ms": "arrival_to_fed_ms",
    "arrival_to_first_token": "arrival_to_first_token_ms",
    "arrival_to_first_token_ms": "arrival_to_first_token_ms",
    "arrival_to_done": "arrival_to_done_ms",
    "arrival_to_done_ms": "arrival_to_done_ms",
    "turn_wall": "arrival_to_done_ms",
    "turn_wall_ms": "arrival_to_done_ms",
}


def parse_b70_prof(stderr_text: str) -> dict[str, Any]:
    """Parse [B70_PROF:...] stderr telemetry into legacy buckets + canonical 12-stage E2E dict."""
    stages: dict[str, float] = {
        "preprocess_ms": 0.0,
        "vit_matmul_ms": 0.0,
        "vit_attn_ms": 0.0,
        "image_d2h_ms": 0.0,
        "image_h2d_ms": 0.0,
        "mrope_ms": 0.0,
    }
    raw_buckets: dict[str, float] = {}
    canonical: dict[str, float | None] = {k: None for k in STAGE_TIMER_KEYS}
    prefill_chunks_list: list[float] = []
    saw_any = False

    bucket_map = {
        "preprocess": "preprocess_ms",
        "vit_preprocess": "preprocess_ms",
        "pack_pos": "preprocess_ms",
        "pil_bicubic_resize_slice_norm": "preprocess_ms",
        "vit_matmul": "vit_matmul_ms",
        "vit_gemm": "vit_matmul_ms",
        "vit_ffn": "vit_matmul_ms",
        "vit_gpu": "vit_matmul_ms",
        "vit_attn": "vit_attn_ms",
        "vit_attention": "vit_attn_ms",
        "picture_swa": "vit_attn_ms",
        "image_d2h": "image_d2h_ms",
        "image_h2d": "image_h2d_ms",
        "mrope": "mrope_ms",
        "q35_mrope": "mrope_ms",
    }

    def _accum_canonical(name: str, ms: float) -> None:
        canon_key = _CANONICAL_STAGE_MAP.get(name)
        if canon_key:
            prev = canonical[canon_key]
            canonical[canon_key] = round((prev if prev is not None else 0.0) + ms, 4)
            if canon_key == "thinker_prefill_chunks_ms":
                prefill_chunks_list.append(round(ms, 4))

    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("[B70_PROF:"):
            continue
        m_ev = _PROF_EVENT_RE.match(line)
        if m_ev:
            saw_any = True
            _, name, _, gpu_us = m_ev.groups()
            ms = float(gpu_us) / 1000.0
            raw_buckets[name] = round(raw_buckets.get(name, 0.0) + ms, 4)
            target = bucket_map.get(name)
            if target:
                stages[target] = round(stages[target] + ms, 4)
            _accum_canonical(name, ms)
            continue

        m_row = _PROF_ROW_RE.match(line)
        if m_row:
            saw_any = True
            _, bucket, ms_step = m_row.group(1), m_row.group(2), float(m_row.group(3))
            if bucket == "bucket":
                continue
            raw_buckets[bucket] = round(raw_buckets.get(bucket, 0.0) + ms_step, 4)
            target = bucket_map.get(bucket)
            if target:
                stages[target] = round(stages[target] + ms_step, 4)
            _accum_canonical(bucket, ms_step)
            continue

        m_tag = _PROF_TAG_RE.match(line)
        if not m_tag:
            continue
        tag, body = m_tag.group(1), m_tag.group(2)
        tokens = body.split()
        if not tokens:
            continue
        kvs = dict(_PROF_KV_RE.findall(body))
        if not kvs:
            continue
        saw_any = True

        # Format A: "[B70_PROF:minicpmo_vision] <stage_name> ... (gpu_us|cpu_us|wall_us|us|ms|chunk_ms)=..."
        if "=" not in tokens[0]:
            name = tokens[0]
            chunk_list_raw = kvs.get("chunk_ms") or kvs.get("chunks_ms")
            if chunk_list_raw:
                vals = [float(x) for x in chunk_list_raw.split(",") if x]
                total_ms = sum(vals)
                raw_buckets[name] = round(raw_buckets.get(name, 0.0) + total_ms, 4)
                canon_key = _CANONICAL_STAGE_MAP.get(name)
                if canon_key:
                    prev = canonical[canon_key]
                    canonical[canon_key] = round((prev if prev is not None else 0.0) + total_ms, 4)
                if canon_key == "thinker_prefill_chunks_ms" or name in ("thinker_prefill_chunks", "prefill_chunk"):
                    prefill_chunks_list.extend(round(v, 4) for v in vals)
                continue

            ms_val: float | None = None
            for uk, scale in (("ms", 1.0), ("wall_ms", 1.0), ("gpu_ms", 1.0), ("cpu_ms", 1.0),
                              ("gpu_us", 1e-3), ("cpu_us", 1e-3), ("wall_us", 1e-3), ("us", 1e-3)):
                if uk in kvs:
                    try:
                        ms_val = float(kvs[uk]) * scale
                        break
                    except ValueError:
                        pass
            if ms_val is not None:
                raw_buckets[name] = round(raw_buckets.get(name, 0.0) + ms_val, 4)
                target = bucket_map.get(name)
                if target:
                    stages[target] = round(stages[target] + ms_val, 4)
                _accum_canonical(name, ms_val)
            continue

        # Format B: "[B70_PROF:minicpmo_vision] vit_gpu_ms=19.8 patchify_hwc_ms=1.1 ..."
        for k, v in kvs.items():
            if k in ("chunk_ms", "chunks_ms", "thinker_prefill_chunk_list_ms"):
                try:
                    vals = [float(x) for x in v.split(",") if x]
                except ValueError:
                    continue
                if vals:
                    prefill_chunks_list.extend(round(x, 4) for x in vals)
                    prev = canonical["thinker_prefill_chunks_ms"]
                    canonical["thinker_prefill_chunks_ms"] = round((prev if prev is not None else 0.0) + sum(vals), 4)
                continue
            scale = 1.0
            base_k = k
            if k.endswith("_us"):
                scale = 1e-3
                base_k = k[:-3]
            elif k.endswith("_ms"):
                scale = 1.0
                base_k = k[:-3]
            else:
                continue
            try:
                ms_val = float(v) * scale
            except ValueError:
                continue
            raw_buckets[base_k] = round(raw_buckets.get(base_k, 0.0) + ms_val, 4)
            target = bucket_map.get(base_k)
            if target:
                stages[target] = round(stages[target] + ms_val, 4)
            if base_k in _CANONICAL_STAGE_MAP:
                _accum_canonical(base_k, ms_val)
            elif tag == "qwen35_prefill" and base_k in ("dev_total", "wall_total", "dev_step"):
                _accum_canonical("thinker_prefill_chunks", ms_val)

    stage_timers_dict: dict[str, Any] = {
        **canonical,
        "thinker_prefill_chunk_list_ms": prefill_chunks_list if prefill_chunks_list else None,
    }
    return {
        "enabled": saw_any,
        **stages,
        "stage_timers": stage_timers_dict,
        "thinker_prefill_chunk_list_ms": prefill_chunks_list if prefill_chunks_list else None,
        "raw_buckets": raw_buckets,
    }


def _validate_max_slice_nums(value: Any) -> int:
    """Strictly validate max_slice_nums in 1..9 (reject bools, floats, strings, out-of-range)."""
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 9):
        raise ValueError(f"max_slice_nums must be an integer in 1..9, got {value!r}")
    return value


def _extract_effective_slice_metadata(
    chunks: Any,
    slice_count: Any = None,
) -> tuple[list[int] | None, int | None]:
    """Normalize effective_chunks and effective_slice_count; returns (None, None) when unexposed."""
    eff_chunks: list[int] | None = None
    if isinstance(chunks, (list, tuple)) and len(chunks) > 0:
        if all(isinstance(c, int) and not isinstance(c, bool) and c > 0 for c in chunks):
            eff_chunks = [int(c) for c in chunks]
        else:
            raise ValueError(f"Invalid effective_chunks: {chunks!r}")
    eff_slices: int | None = None
    if slice_count is not None:
        if isinstance(slice_count, bool) or not isinstance(slice_count, int) or slice_count < 0:
            raise ValueError(f"Invalid effective_slice_count: {slice_count!r}")
        eff_slices = int(slice_count)
    if eff_chunks is not None:
        derived_slices = max(0, len(eff_chunks) - 1)
        if eff_slices is not None and eff_slices != derived_slices:
            raise ValueError(
                f"Inconsistent effective_slice_count={eff_slices} vs effective_chunks={eff_chunks} (expected {derived_slices})"
            )
        eff_slices = derived_slices
    return eff_chunks, eff_slices


def _max_chunks_for_cap(max_slice_nums: int) -> tuple[int, int]:
    """Return `(max_chunks, max_refined_slices)` for MiniCPM-o `max_slice_nums` in 1..9.

    Per `minicpmo_vision.hpp::best_grid`, `max_slice_nums == 1` yields `{0, 0}` ->
    overview ONLY (`1` chunk total, `0` refined slices). Caps `2..9` allow `1` overview
    plus up to `cap` refined slices (`<= cap + 1` chunks total).
    """
    ms = _validate_max_slice_nums(max_slice_nums)
    if ms == 1:
        return 1, 0
    return ms + 1, ms


def classify_frame_scope(
    *,
    cached: bool | None = None,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    adaptive: bool = False,
    effective_chunks: list[int] | tuple[int, ...] | None = None,
    effective_slice_count: int | None = None,
) -> str:
    """Classify a vision run into strict #790/#795 scope buckets (tri-state cached; fail-closed on missing/contradictory slice evidence)."""
    if cached is True:
        return "cached"
    if cached is None:
        return "unqualified"
    if not isinstance(cached, bool):
        raise ValueError(f"cached must be bool or None, got {cached!r}")
    ms = _validate_max_slice_nums(int(max_slice_nums))
    eff_chunks, eff_slices = _extract_effective_slice_metadata(effective_chunks, effective_slice_count)
    # Missing or contradictory effective slice evidence MUST unqualify (never 'reduced_slice' or 'fresh_full_detail').
    if eff_chunks is None or eff_slices is None:
        return "unqualified"
    max_chunks, max_refined = _max_chunks_for_cap(ms)
    if eff_slices > max_refined or len(eff_chunks) > max_chunks:
        return "unqualified"
    if adaptive:
        return "adaptive"
    if ms < MINICPMO_DEFAULT_MAX_SLICE_NUMS:
        return "reduced_slice"
    return "fresh_full_detail"


def _scope_qualification_reason(
    *,
    cached: bool | None,
    max_slice_nums: int,
    adaptive: bool,
    effective_chunks: list[int] | tuple[int, ...] | None,
    effective_slice_count: int | None,
) -> str:
    if cached is True:
        return "cached_hit"
    if cached is None:
        return "unknown_cache_state"
    ms = int(max_slice_nums)
    eff_chunks, eff_slices = _extract_effective_slice_metadata(effective_chunks, effective_slice_count)
    if eff_chunks is None or eff_slices is None:
        return "missing_effective_slice_evidence"
    max_chunks, max_refined = _max_chunks_for_cap(ms)
    if eff_slices > max_refined or len(eff_chunks) > max_chunks:
        return f"contradictory_effective_slices_{eff_slices}_chunks_{len(eff_chunks)}_gt_max_{max_chunks}_cap_{ms}"
    if adaptive:
        return "adaptive_mode"
    if ms < MINICPMO_DEFAULT_MAX_SLICE_NUMS:
        return f"reduced_slice_max_{ms}"
    return "verified_fresh_full_detail"


def compute_scope_fps(
    stage_timers: dict[str, Any],
    *,
    encode_cold_ms: float | None = None,
    turn_wall_ms: float | None = None,
    committed_turn_ms: float | None = None,
) -> dict[str, Any]:
    """Compute all mutually distinct #790/#795 FPS metrics with zero fallback conflation.

    - vit_gpu_fps:        1000 / vit_gpu_ms ONLY when measured vit_gpu_ms > 0 (never falls back to encode_cold_ms)
    - image_encode_fps:   1000 / encode_cold_ms (total image encode latency)
    - raw_frame_e2e_fps:  1000 / arrival_to_fed_ms (frame arrival -> @@FED)
    - ttft_fps:           1000 / arrival_to_first_token_ms (frame arrival -> first token)
    - committed_turn_fps: 1000 / arrival_to_done_ms or turn_wall_ms (arrival -> completed turn; NEVER falls back to TTFT!)
    """
    vit_ms = stage_timers.get("vit_gpu_ms")
    if isinstance(vit_ms, (int, float)) and not isinstance(vit_ms, bool) and vit_ms > 0.0:
        vit_gpu_fps: float | None = round(1000.0 / float(vit_ms), 2)
        vit_gpu_fps_denom: str | None = "vit_gpu_ms"
    else:
        vit_gpu_fps = None
        vit_gpu_fps_denom = None

    if isinstance(encode_cold_ms, (int, float)) and not isinstance(encode_cold_ms, bool) and encode_cold_ms > 0.0:
        image_encode_fps: float | None = round(1000.0 / float(encode_cold_ms), 2)
        image_encode_fps_denom: str | None = "encode_cold_ms"
    else:
        image_encode_fps = None
        image_encode_fps_denom = None

    fed_ms = stage_timers.get("arrival_to_fed_ms")
    if isinstance(fed_ms, (int, float)) and not isinstance(fed_ms, bool) and fed_ms > 0.0:
        raw_frame_e2e_fps: float | None = round(1000.0 / float(fed_ms), 2)
        raw_frame_e2e_fps_denom: str | None = "arrival_to_fed_ms"
    else:
        raw_frame_e2e_fps = None
        raw_frame_e2e_fps_denom = None

    first_tok_ms = stage_timers.get("arrival_to_first_token_ms")
    if isinstance(first_tok_ms, (int, float)) and not isinstance(first_tok_ms, bool) and first_tok_ms > 0.0:
        ttft_fps: float | None = round(1000.0 / float(first_tok_ms), 2)
        ttft_fps_denom: str | None = "arrival_to_first_token_ms"
    else:
        ttft_fps = None
        ttft_fps_denom = None

    # Prefer measured arrival_to_done_ms / turn_wall_ms; NEVER fall back to arrival_to_first_token_ms!
    done_ms = stage_timers.get("arrival_to_done_ms")
    if isinstance(done_ms, (int, float)) and not isinstance(done_ms, bool) and done_ms > 0.0:
        committed_turn_fps: float | None = round(1000.0 / float(done_ms), 2)
        committed_turn_fps_denom: str | None = "arrival_to_done_ms"
    elif isinstance(turn_wall_ms, (int, float)) and not isinstance(turn_wall_ms, bool) and turn_wall_ms > 0.0:
        committed_turn_fps = round(1000.0 / float(turn_wall_ms), 2)
        committed_turn_fps_denom = "turn_wall_ms"
    elif isinstance(committed_turn_ms, (int, float)) and not isinstance(committed_turn_ms, bool) and committed_turn_ms > 0.0:
        committed_turn_fps = round(1000.0 / float(committed_turn_ms), 2)
        committed_turn_fps_denom = "turn_wall_ms"
    else:
        committed_turn_fps = None
        committed_turn_fps_denom = None

    return {
        "vit_gpu_fps": vit_gpu_fps,
        "vit_gpu_fps_denom": vit_gpu_fps_denom,
        "image_encode_fps": image_encode_fps,
        "image_encode_fps_denom": image_encode_fps_denom,
        "raw_frame_e2e_fps": raw_frame_e2e_fps,
        "raw_frame_e2e_fps_denom": raw_frame_e2e_fps_denom,
        "ttft_fps": ttft_fps,
        "ttft_fps_denom": ttft_fps_denom,
        "committed_turn_fps": committed_turn_fps,
        "committed_turn_fps_denom": committed_turn_fps_denom,
    }


def _derive_run_scope(r: dict[str, Any], idx: int) -> tuple[str, bool | None, int, bool, list[int] | None, int | None]:
    res_id = r.get("resolution_id", f"run[{idx}]")
    # Tri-state cached: missing key or None stays None (never coerced to False!)
    raw_cached = r.get("cached", None)
    if raw_cached is not None and not isinstance(raw_cached, bool):
        raise ValueError(f"#790/#795 invalid cached value on {res_id}: {raw_cached!r}")
    req_ms = r.get("requested_max_slice_nums", r.get("max_slice_nums", MINICPMO_DEFAULT_MAX_SLICE_NUMS))
    ms = _validate_max_slice_nums(req_ms)
    adaptive = bool(r.get("adaptive", False))
    eff_chunks, eff_slices = _extract_effective_slice_metadata(
        r.get("effective_chunks"),
        r.get("effective_slice_count"),
    )
    derived = classify_frame_scope(
        cached=raw_cached,
        max_slice_nums=ms,
        adaptive=adaptive,
        effective_chunks=eff_chunks,
        effective_slice_count=eff_slices,
    )
    declared = r.get("frame_scope")
    if declared is not None and declared != derived:
        raise ValueError(
            f"#790/#795 scope tag mismatch on {res_id}: declared frame_scope={declared!r} "
            f"contradicts metadata (cached={raw_cached!r}, max_slice_nums={ms}, adaptive={adaptive}, "
            f"effective_chunks={eff_chunks!r}, effective_slice_count={eff_slices!r} -> {derived!r})"
        )
    return derived, raw_cached, ms, adaptive, eff_chunks, eff_slices


def validate_no_scope_mixing(runs: list[dict[str, Any]], *, required_scope: str = "fresh_full_detail") -> None:
    """Hard-fail (ValueError) if cached, unknown-cache, missing-slice-evidence, reduced_slice, or adaptive runs contaminate fresh_full_detail."""
    if required_scope not in FRAME_SCOPES:
        raise ValueError(f"Unknown #790 frame_scope {required_scope!r}; expected one of {FRAME_SCOPES}")
    for idx, r in enumerate(runs):
        res_id = r.get("resolution_id", f"run[{idx}]")
        derived, raw_cached, ms, adaptive, eff_chunks, eff_slices = _derive_run_scope(r, idx)
        if derived != required_scope:
            raise ValueError(
                f"#790/#795 scope contamination on {res_id}: cannot include {derived!r} run "
                f"(cached={raw_cached!r}, max_slice_nums={ms}, adaptive={adaptive}, "
                f"effective_chunks={eff_chunks!r}, effective_slice_count={eff_slices!r}) "
                f"in {required_scope!r} summary"
            )


def summarize_scope_metrics(
    runs: list[dict[str, Any]],
    *,
    require_fresh_full_detail: bool = False,
) -> dict[str, Any]:
    """Partition runs strictly by #790/#795 frame_scope and aggregate unconflated FPS per bucket."""
    if require_fresh_full_detail:
        validate_no_scope_mixing(runs, required_scope="fresh_full_detail")

    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in FRAME_SCOPES}
    for idx, r in enumerate(runs):
        derived, _, _, _, _, _ = _derive_run_scope(r, idx)
        buckets[derived].append(r)

    def _agg(metric_key: str, group: list[dict[str, Any]]) -> dict[str, Any] | None:
        vals = [float(r[metric_key]) for r in group
                if isinstance(r.get(metric_key), (int, float)) and not isinstance(r.get(metric_key), bool)]
        if not vals:
            return None
        return {
            "count": len(vals),
            "mean": round(statistics.mean(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }

    summary_buckets: dict[str, Any] = {}
    for scope_name, group in buckets.items():
        if group:
            validate_no_scope_mixing(group, required_scope=scope_name)
        summary_buckets[scope_name] = {
            "run_count": len(group),
            "vit_gpu_fps": _agg("vit_gpu_fps", group),
            "image_encode_fps": _agg("image_encode_fps", group),
            "raw_frame_e2e_fps": _agg("raw_frame_e2e_fps", group),
            "ttft_fps": _agg("ttft_fps", group),
            "committed_turn_fps": _agg("committed_turn_fps", group),
            "pure_decode_tok_s": _agg("pure_decode_tok_s", group),
            "e2e_wall_output_tok_s": _agg("e2e_wall_output_tok_s", group),
            "resolutions": [r.get("resolution_id") for r in group],
        }

    non_fresh_count = sum(len(buckets[s]) for s in FRAME_SCOPES if s != "fresh_full_detail")
    return {
        "policy": "#790_#795_strict_no_scope_mixing",
        "fresh_full_detail_count": len(buckets["fresh_full_detail"]),
        "non_fresh_count": non_fresh_count,
        "unqualified_count": len(buckets["unqualified"]),
        "contaminated": len(buckets["fresh_full_detail"]) > 0 and non_fresh_count > 0,
        "buckets": summary_buckets,
    }


# --------------------------------------------------------------------------- direct --serve engine pipe

class EnginePipeClient:
    """Safe subprocess (or in-memory transport) wrapper around `b70_engine --serve` protocol."""

    def __init__(
        self,
        cmd: list[str],
        env: dict[str, str] | None = None,
        timeout_s: float = 180.0,
        *,
        vision_framing: str = "",
        transport: Any = None,
        _force_threaded_stdout: bool = False,
    ) -> None:
        self.cmd = cmd
        self.timeout_s = timeout_s
        self.vision_framing = vision_framing
        self._transport = transport
        self.capabilities: dict[str, str] = {}
        self.ready_info: dict[str, str] = {}
        self.arch = "qwen35"
        self.ctx = 8192
        self.eos_id = -1
        self.has_tok = False
        self.has_g2 = False
        self._hf_tok: Any = None
        if transport is None and "--model" in cmd:
            m_idx = cmd.index("--model")
            if m_idx + 1 < len(cmd):
                tok_json = Path(cmd[m_idx + 1]) / "tokenizer.json"
                if tok_json.is_file():
                    try:
                        from tokenizers import Tokenizer
                        self._hf_tok = Tokenizer.from_file(str(tok_json))
                    except Exception:
                        self._hf_tok = None
        self._rx_buf = bytearray()
        self._stderr_lines: deque[str] = deque(maxlen=4096)
        self._closed = False
        self._shm_attached = False
        self._shm_slots = 0
        self._shm_slot_bytes = 0
        self._shm_ring: Any = None
        self._shm_vshm: Any = None
        self.proc: Any = None
        self._stderr_thread: threading.Thread | None = None
        self._stdout_queue: queue.Queue[bytes | BaseException | None] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stdout_eof: bool = False
        self._use_threaded_stdout: bool = bool(_force_threaded_stdout or sys.platform == "win32")

        if self._transport is not None:
            try:
                self._wait_ready()
            except BaseException:
                self.close()
                raise
            return

        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=proc_env,
            text=False,
            bufsize=0,
        )
        try:
            assert self.proc.stdin is not None and self.proc.stdout is not None and self.proc.stderr is not None
            self._in_fd = self.proc.stdin.fileno()
            self._out_fd = self.proc.stdout.fileno()
            if self._use_threaded_stdout:
                self._stdout_queue = queue.Queue()
                self._stdout_thread = threading.Thread(target=self._drain_stdout_chunks, daemon=True)
                self._stdout_thread.start()
            self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
            self._stderr_thread.start()
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _drain_stdout_chunks(self) -> None:
        """Windows-safe blocking pipe reader (avoids WinError 10038 from select() on pipes)."""
        q = self._stdout_queue
        assert q is not None
        try:
            while True:
                chunk = os.read(self._out_fd, 65536)
                if not chunk:
                    q.put(None)
                    return
                q.put(chunk)
        except OSError as exc:
            if not self._closed:
                q.put(exc)
            q.put(None)
        except BaseException as exc:
            q.put(exc)
            q.put(None)

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for raw in iter(self.proc.stderr.readline, b""):
                self._stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        except Exception:
            pass

    def stderr_text(self) -> str:
        if getattr(self, "_transport", None) is not None:
            return self._transport.stderr_text()
        return "\n".join(self._stderr_lines)

    def stderr_offset(self) -> int:
        if getattr(self, "_transport", None) is not None:
            return len(self._transport.stderr_lines)
        return len(self._stderr_lines)

    def stderr_since(self, offset: int) -> str:
        if getattr(self, "_transport", None) is not None:
            return "\n".join(self._transport.stderr_lines[offset:])
        lines = list(self._stderr_lines)
        return "\n".join(lines[offset:]) if offset < len(lines) else ""

    def _write_all(self, data: bytes) -> None:
        if getattr(self, "_transport", None) is not None:
            self._transport.write(data)
            return
        mv = memoryview(data)
        sent = 0
        while sent < len(mv):
            n = os.write(self._in_fd, mv[sent:])
            if n <= 0:
                raise BrokenPipeError("b70_engine stdin closed")
            sent += n

    def _readline_bytes(self, timeout_s: float | None = None) -> bytes:
        if getattr(self, "_transport", None) is not None:
            return self._transport.readline_bytes(timeout_s=timeout_s)
        wait_s = self.timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + wait_s
        buf = self._rx_buf
        scanned = 0
        while True:
            nl = buf.find(b"\n", scanned)
            if nl != -1:
                line = bytes(buf[:nl + 1])
                del buf[:nl + 1]
                return line
            if self._stdout_eof:
                if buf:
                    rem_bytes = bytes(buf)
                    buf.clear()
                    return rem_bytes
                return b""
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Timed out after {wait_s:.1f}s waiting for b70_engine reply")
            if self._stdout_queue is not None:
                try:
                    item = self._stdout_queue.get(timeout=rem)
                except queue.Empty as exc:
                    raise TimeoutError(f"Timed out after {wait_s:.1f}s waiting for b70_engine stdout") from exc
                if isinstance(item, BaseException):
                    raise item
                chunk = b"" if item is None else item
            else:
                sel = selectors.DefaultSelector()
                try:
                    sel.register(self._out_fd, selectors.EVENT_READ)
                    events = sel.select(timeout=rem)
                finally:
                    sel.close()
                if not events:
                    raise TimeoutError(f"Timed out after {wait_s:.1f}s waiting for b70_engine stdout")
                chunk = os.read(self._out_fd, 65536)
            if not chunk:
                self._stdout_eof = True
                if buf:
                    rem_bytes = bytes(buf)
                    buf.clear()
                    return rem_bytes
                return b""
            scanned = len(buf)
            buf.extend(chunk)

    def _readline_str(self, timeout_s: float | None = None) -> str:
        raw = self._readline_bytes(timeout_s=timeout_s)
        if not raw:
            rc = self.proc.poll() if getattr(self, "proc", None) is not None else "eof"
            raise EOFError(f"b70_engine closed stdout unexpectedly (rc={rc})")
        line = raw.decode("utf-8", errors="replace").strip()
        if line.startswith("@@ERR"):
            raise RuntimeError(f"b70_engine returned error: {line}")
        return line

    def _wait_ready(self) -> None:
        while True:
            line = self._readline_str()
            fields = line.split()
            if fields and fields[0] == "@@CAP":
                for tok in fields[1:]:
                    k, sep, v = tok.partition("=")
                    if k and sep:
                        self.capabilities[k] = v
                continue
            if fields and fields[0] == "@@READY":
                for tok in fields[1:]:
                    k, sep, v = tok.partition("=")
                    if k and sep:
                        self.ready_info[k] = v
                self.arch = self.ready_info.get("arch", self.arch)
                if not self.vision_framing and "vision_framing" in self.ready_info:
                    self.vision_framing = self.ready_info["vision_framing"]
                if "ctx" in self.ready_info:
                    self.ctx = int(self.ready_info["ctx"])
                if "eos" in self.ready_info:
                    self.eos_id = int(self.ready_info["eos"])
                self.has_tok = self.ready_info.get("tok") == "1"
                self.has_g2 = self.capabilities.get("g2") == "1"
                return

    @property
    def supports_max_slice_nums(self) -> bool:
        return self.capabilities.get("max_slice_nums") == "1"

    @property
    def supports_shm_ring(self) -> bool:
        return self.capabilities.get("shm_ring") == "1"

    def require_max_slice_nums_support(self, max_slice_nums: int) -> int:
        ms = _validate_max_slice_nums(max_slice_nums)
        if ms != MINICPMO_DEFAULT_MAX_SLICE_NUMS and not self.supports_max_slice_nums:
            raise RuntimeError(
                f"Requested max_slice_nums={ms} (< 9) requires worker @@CAP max_slice_nums=1 "
                f"(fail-closed before sending any I/IS command)"
            )
        return ms

    def require_shm_ring_support(self) -> None:
        if not self.supports_shm_ring:
            raise RuntimeError(
                "Requested --shm transport requires worker @@CAP shm_ring=1 "
                "(fail-closed before creating/attaching SHM or sending SR/IS)"
            )

    def open_shm_ring(
        self,
        *,
        slot_payload_bytes: int,
        slot_count: int = 3,
        ring_factory: Callable[..., Any] | None = None,
    ) -> Any:
        """Allocate a `VisionShmRing`, negotiate `SR` -> `@@SHM_OK`, and keep it attached until `close_shm_ring()`."""
        self.require_shm_ring_support()
        if self._shm_ring is not None:
            return self._shm_ring
        vshm = _load_vision_shm_ring_module()
        neg = vshm.parse_shm_ring_caps(self, default_slots=slot_count, default_payload_bytes=slot_payload_bytes)
        if slot_payload_bytes > neg.slot_payload_bytes and "shm_ring_max_bytes" in self.capabilities:
            raise RuntimeError(
                f"Requested SHM payload {slot_payload_bytes} bytes exceeds worker shm_ring_max_bytes={neg.slot_payload_bytes}"
            )
        use_slots = min(slot_count, neg.slot_count) if "shm_ring_slots" in self.capabilities else slot_count
        use_slots = max(vshm.MIN_SLOT_COUNT, use_slots)
        create_fn = vshm.VisionShmRing.create if ring_factory is None else ring_factory
        ring = create_fn(slot_count=use_slots, slot_payload_bytes=slot_payload_bytes)
        try:
            self._write_all(vshm.format_shm_attach_command(ring).encode("ascii"))
            reply = self._readline_str()
            if not vshm.parse_shm_attach_reply(reply, ring):
                raise RuntimeError(f"Worker rejected SHM ring attach (SR): {reply!r}")
        except BaseException:
            try:
                ring.close()
            except Exception:
                pass
            raise
        self._shm_ring = ring
        self._shm_vshm = vshm
        self._shm_attached = True
        self._shm_slots = ring.slot_count
        self._shm_slot_bytes = ring.slot_payload_bytes
        return ring

    def close_shm_ring(self) -> None:
        """Send fire-and-forget `SR_CLOSE <name>` and close/unlink the owned `VisionShmRing` (idempotent)."""
        ring = getattr(self, "_shm_ring", None)
        vshm = getattr(self, "_shm_vshm", None)
        self._shm_ring = None
        self._shm_vshm = None
        self._shm_attached = False
        self._shm_slots = 0
        self._shm_slot_bytes = 0
        if ring is None:
            return
        try:
            if vshm is not None:
                try:
                    self._write_all(vshm.format_shm_close_command(ring).encode("ascii"))
                except Exception:
                    pass
        finally:
            try:
                ring.close()
            except Exception:
                pass

    def register_shm_rgb(
        self,
        key: int,
        width: int,
        height: int,
        rgb_bytes: bytes | bytearray | memoryview,
        *,
        max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
        slice_cache: bool = False,
    ) -> dict[str, Any]:
        """Publish raw RGB24 bytes into the attached `VisionShmRing`, send native `IS`, and ACK after `@@IMG`."""
        ring = getattr(self, "_shm_ring", None)
        vshm = getattr(self, "_shm_vshm", None)
        if ring is None or vshm is None or not getattr(self, "_shm_attached", False):
            raise RuntimeError("register_shm_rgb requires an attached SHM ring (call open_shm_ring first)")
        ms = self.require_max_slice_nums_support(max_slice_nums)
        t_pub0 = time.perf_counter()
        lease = ring.publish(rgb_bytes, width, height, frame_key=key, max_slice_nums=ms)
        shm_publish_ms = (time.perf_counter() - t_pub0) * 1000.0
        wire = vshm.format_shm_image_command(lease, slice_cache=bool(slice_cache))
        t0 = time.perf_counter()
        try:
            self._write_all(wire.encode("ascii"))
            line = self._readline_str()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            parsed = self._parse_img_reply(line, key, ms, wall_ms, "IS")
        except BaseException:
            try:
                ring.abort_in_flight(lease.seq)
            except Exception:
                pass
            raise
        ring.host_ack_after_wire_reply(lease.seq)
        parsed["transport"] = "shm"
        parsed["shm_slot_index"] = lease.slot_index
        parsed["shm_seq"] = lease.seq
        parsed["shm_publish_ms"] = round(shm_publish_ms, 4)
        return parsed

    def attach_shm_ring(self, name: str, slots: int, slot_bytes: int) -> None:
        """Attach a POSIX SHM vision ring via `SR <name> <slots> <slot_bytes>` -> `@@SHM_OK`."""
        if not self.supports_shm_ring:
            raise RuntimeError("SHM ring attach (SR) requires worker @@CAP shm_ring=1")
        if not name or any(ch.isspace() for ch in name):
            raise ValueError(f"Invalid SHM ring name: {name!r}")
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise ValueError(f"Invalid SHM ring slots: {slots!r}")
        if isinstance(slot_bytes, bool) or not isinstance(slot_bytes, int) or slot_bytes < 1:
            raise ValueError(f"Invalid SHM ring slot_bytes: {slot_bytes!r}")
        self._write_all(f"SR {name} {slots} {slot_bytes}\n".encode("ascii"))
        reply = self._readline_str()
        if reply != "@@SHM_OK" and not reply.startswith("@@SHM_OK "):
            raise RuntimeError(f"Unexpected SR reply: {reply!r}")
        self._shm_attached = True
        self._shm_slots = slots
        self._shm_slot_bytes = slot_bytes

    def _parse_img_reply(
        self,
        line: str,
        key: int,
        ms: int,
        wall_ms: float,
        cmd_label: str,
    ) -> dict[str, Any]:
        parts = line.split()
        if len(parts) < 5 or parts[0] != "@@IMG":
            raise RuntimeError(f"Unexpected {cmd_label} reply: {line!r}")
        rkey = int(parts[1])
        rows = int(parts[2])
        first_id = int(parts[3])
        engine_ms = float(parts[4]) * 1000.0
        extra = parts[5:]
        cached = "cached" in extra
        chunk_counts: list[int] = []
        has_chunks_field = False
        slice_hits: int | None = None
        slice_misses: int | None = None
        slice_total: int | None = None
        slice_cache_ms: float | None = None
        for tok in extra:
            if tok.startswith("chunks="):
                if has_chunks_field:
                    raise RuntimeError(f"Duplicate @@IMG chunks= specification: {line!r}")
                has_chunks_field = True
                raw_chunks = tok[len("chunks="):]
                chunk_counts = [int(x) for x in raw_chunks.split(",") if x]
                if not chunk_counts or any(c <= 0 for c in chunk_counts):
                    raise RuntimeError(f"Invalid @@IMG chunks= specification: {tok!r}")
                if sum(chunk_counts) != rows:
                    raise RuntimeError(
                        f"Mismatched @@IMG chunks= sum {sum(chunk_counts)} != rows {rows} ({tok!r})"
                    )
            elif tok.startswith("slice_hits="):
                raw_sh = tok.split("=", 1)[1]
                if raw_sh.isascii() and raw_sh.isdigit():
                    slice_hits = int(raw_sh)
            elif tok.startswith("slice_misses="):
                raw_sm = tok.split("=", 1)[1]
                if raw_sm.isascii() and raw_sm.isdigit():
                    slice_misses = int(raw_sm)
            elif tok.startswith("slice_total="):
                raw_st = tok.split("=", 1)[1]
                if raw_st.isascii() and raw_st.isdigit() and int(raw_st) > 0:
                    slice_total = int(raw_st)
            elif tok.startswith("slice_cache_ms="):
                raw_sc = tok.split("=", 1)[1]
                try:
                    sc_val = float(raw_sc)
                    if math.isfinite(sc_val) and sc_val >= 0.0:
                        slice_cache_ms = round(sc_val, 4)
                except ValueError:
                    slice_cache_ms = None
        if rkey != key:
            raise RuntimeError(f"Mismatched @@IMG key {rkey} != {key}")
        effective_chunks: list[int] | None = list(chunk_counts) if has_chunks_field else None
        effective_slice_count: int | None = max(0, len(chunk_counts) - 1) if has_chunks_field else None
        # Fail closed on contradictory replies where observed chunks/slices exceed requested max_slice_nums!
        # Note: max_slice_nums=1 means overview ONLY (max 1 chunk / 0 refined slices); 2..9 allow max cap+1 chunks.
        if effective_chunks is not None and effective_slice_count is not None:
            max_chunks, max_refined = _max_chunks_for_cap(ms)
            if effective_slice_count > max_refined or len(effective_chunks) > max_chunks:
                raise RuntimeError(
                    f"Contradictory @@IMG reply: requested max_slice_nums={ms} "
                    f"(max {max_chunks} chunks / {max_refined} refined slices), got {len(effective_chunks)} chunks "
                    f"/ {effective_slice_count} refined slices ({line!r})"
                )
        return {
            "key": rkey,
            "rows": rows,
            "first_id": first_id,
            "ids": list(range(first_id, first_id + rows)),
            "chunk_counts": chunk_counts,
            "requested_max_slice_nums": ms,
            "effective_chunks": effective_chunks,
            "effective_slice_count": effective_slice_count,
            "engine_encode_ms": round(engine_ms, 3),
            "wall_encode_ms": round(wall_ms, 3),
            "cached": cached,
            "slice_hits": slice_hits,
            "slice_misses": slice_misses,
            "slice_total": slice_total,
            "slice_cache_ms": slice_cache_ms,
        }

    @property
    def supports_exact_slice_cache(self) -> bool:
        return (
            self.capabilities.get("exact_slice_cache") == "1"
            or self.capabilities.get("video_slice_cache") == "1"
        )

    def register_image(
        self,
        key: int,
        width: int,
        height: int,
        rgb_path: Path,
        *,
        max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
        slice_cache: bool = False,
    ) -> dict[str, Any]:
        """Register a file-staged RGB24 image via `I <key> <width> <height> <rgb_path> [max_slices=N] [slice_cache=1]`."""
        ms = self.require_max_slice_nums_support(max_slice_nums)
        parts = [f"I {key} {width} {height} {rgb_path}"]
        if ms != MINICPMO_DEFAULT_MAX_SLICE_NUMS:
            parts.append(f"max_slices={ms}")
        if slice_cache:
            parts.append("slice_cache=1")
        wire = " ".join(parts) + "\n"
        t0 = time.perf_counter()
        self._write_all(wire.encode("utf-8"))
        line = self._readline_str()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return self._parse_img_reply(line, key, ms, wall_ms, "I")

    def register_shm_image(
        self,
        key: int,
        slot_idx: int,
        seq: int,
        width: int,
        height: int,
        byte_len: int,
        *,
        max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    ) -> dict[str, Any]:
        """Register an SHM-ring RGB24 frame via `IS <key> <slot_idx> <seq> <width> <height> <byte_len> [max_slices=N]`."""
        if not getattr(self, "_shm_attached", False):
            raise RuntimeError("IS requires prior SR <name> <slots> <slot_bytes> -> @@SHM_OK attach")
        ms = self.require_max_slice_nums_support(max_slice_nums)
        if isinstance(slot_idx, bool) or not isinstance(slot_idx, int) or not (0 <= slot_idx < self._shm_slots):
            raise ValueError(f"Invalid SHM slot_idx={slot_idx!r} (slots={self._shm_slots})")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError(f"Invalid SHM seq={seq!r}")
        expected_bytes = width * height * 3
        if isinstance(byte_len, bool) or not isinstance(byte_len, int) or byte_len != expected_bytes or byte_len > self._shm_slot_bytes:
            raise ValueError(f"Invalid SHM byte_len={byte_len!r} (expected {expected_bytes}, max {self._shm_slot_bytes})")
        wire = (
            f"IS {key} {slot_idx} {seq} {width} {height} {byte_len}\n"
            if ms == MINICPMO_DEFAULT_MAX_SLICE_NUMS
            else f"IS {key} {slot_idx} {seq} {width} {height} {byte_len} max_slices={ms}\n"
        )
        t0 = time.perf_counter()
        self._write_all(wire.encode("ascii"))
        line = self._readline_str()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return self._parse_img_reply(line, key, ms, wall_ms, "IS")

    def register_video(self, key: int, n_frames: int, width: int, height: int,
                       concat_rgb_path: Path) -> dict[str, Any]:
        """Native temporal video: ``V <key> <n_frames> <w> <h> <concat_rgb_path>`` -> ``@@IMG`` (one block)."""
        t0 = time.perf_counter()
        self._write_all(f"V {key} {n_frames} {width} {height} {concat_rgb_path}\n".encode("utf-8"))
        line = self._readline_str()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        parts = line.split()
        if parts[:1] == ["@@ERR"]:
            raise RuntimeError(f"V rejected: {line!r}")
        if len(parts) < 5 or parts[0] != "@@IMG":
            raise RuntimeError(f"Unexpected V reply: {line!r}")
        rkey, rows, first_id = int(parts[1]), int(parts[2]), int(parts[3])
        if rkey != key:
            raise RuntimeError(f"Mismatched @@IMG key {rkey} != {key}")
        return {
            "key": rkey,
            "rows": rows,
            "first_id": first_id,
            "ids": list(range(first_id, first_id + rows)),
            "engine_encode_ms": round(float(parts[4]) * 1000.0, 3),
            "wall_encode_ms": round(wall_ms, 3),
            "cached": "cached" in parts[5:],
        }

    def encode_text(self, text: str, parse_special: bool = True) -> list[int]:
        if not self.has_tok:
            if self._hf_tok is not None:
                return [int(x) for x in self._hf_tok.encode(text, add_special_tokens=False).ids]
            return [int(b) + 10 for b in text.encode("utf-8")[:64]] or [1]
        cmd = "E" if parse_special else "E0"
        hx = text.encode("utf-8").hex()
        self._write_all(f"{cmd} {hx}\n".encode("ascii"))
        line = self._readline_str()
        parts = line.split()
        if not parts or parts[0] != "@@IDS":
            raise RuntimeError(f"Unexpected {cmd} reply: {line!r}")
        return [int(x) for x in parts[1:]]

    def decode_tokens(self, ids: list[int]) -> str:
        if not ids:
            return ""
        if not self.has_tok:
            if self._hf_tok is not None:
                return str(self._hf_tok.decode([int(x) for x in ids if int(x) >= 0], skip_special_tokens=False))
            return ""
        spaced = " ".join(str(t) for t in ids)
        self._write_all(f"D {spaced}\n".encode("ascii"))
        line = self._readline_str()
        parts = line.split(maxsplit=1)
        if not parts or parts[0] not in ("@@HEX", "@@TEXT"):
            return ""
        if len(parts) == 1:
            return ""
        return bytes.fromhex(parts[1]).decode("utf-8", errors="replace")

    def reset(self) -> None:
        self._write_all(b"R\n")
        line = self._readline_str()
        if line != "@@OK":
            raise RuntimeError(f"Unexpected R reply: {line!r}")

    def wrap_vision_ids(self, pic_ids: list[int], chunk_counts: list[int] | None = None) -> list[int]:
        is_minicpmo5 = (
            getattr(self, "vision_framing", "") == "minicpmo5"
            or getattr(self, "ready_info", {}).get("vision_framing") == "minicpmo5"
            or bool(chunk_counts)
        )
        if is_minicpmo5:
            counts = list(chunk_counts) if chunk_counts else [len(pic_ids)]
            if sum(counts) != len(pic_ids):
                raise ValueError(f"MiniCPM-o chunk_counts sum {sum(counts)} != len(pic_ids) {len(pic_ids)}")
            img_start = self.encode_text("<image>", parse_special=True)
            img_end = self.encode_text("</image>", parse_special=True)
            out = list(img_start) + pic_ids[:counts[0]] + list(img_end)
            if len(counts) > 1:
                slice_start = self.encode_text("<slice>", parse_special=True)
                slice_end = self.encode_text("</slice>", parse_special=True)
                off = counts[0]
                for c_len in counts[1:]:
                    out.extend(slice_start)
                    out.extend(pic_ids[off:off + c_len])
                    out.extend(slice_end)
                    off += c_len
            return out
        if self.arch in ("qwen35", "qwen35moe", "qwen4exp"):
            start = self.encode_text("<|vision_start|>", parse_special=True)
            end = self.encode_text("<|vision_end|>", parse_special=True)
            if len(start) == 1 and len(end) == 1:
                return start + pic_ids + end
        elif self.arch == "gemma4":
            start = self.encode_text("<|image>", parse_special=True)
            end = self.encode_text("<image|>", parse_special=True)
            if len(start) == 1 and len(end) == 1:
                return start + pic_ids + end
        elif self.arch in ("lfm2", "lfm2moe", "lfm3", "muse-glimmer"):
            # Wave-16P / Wave-24M: LFM2-VL and Muse Glimmer 1.5 wrap registered image rows in single-token delimiters.
            start = self.encode_text("<|image_start|>", parse_special=True)
            end = self.encode_text("<|image_end|>", parse_special=True)
            if len(start) == 1 and len(end) == 1:
                return start + pic_ids + end
        return list(pic_ids)

    def build_chat_prompt_ids(self, pic_ids: list[int], user_prompt: str,
                              chunk_counts: list[int] | None = None) -> list[int]:
        vis = self.wrap_vision_ids(pic_ids, chunk_counts=chunk_counts)
        if self.arch == "muse-glimmer":
            pre = self.encode_text(
                '<|begin_of_text|><|start|>system<|message|>'
                'You are an open source large language model trained by Meta Superintelligence Labs\n\n'
                'Knowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\n'
                '# Valid recipients: "self", "commentary", "user".'
                '<|eot|><|start|>user<|message|>',
                parse_special=True,
            )
            body = self.encode_text("\n" + user_prompt, parse_special=False)
            post = self.encode_text(
                "<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>",
                parse_special=True,
            )
            return pre + vis + body + post
        if self.arch in ("qwen35", "qwen35moe", "qwen4exp"):
            pre = self.encode_text("<|im_start|>user\n", parse_special=True)
            body = self.encode_text("\n" + user_prompt, parse_special=False)
            post = self.encode_text("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
            return pre + vis + body + post
        if self.arch in ("inkling2", "inkling2_loop"):
            pre = self.encode_text("<|startoftext|><|role_user|><|content_text|>", parse_special=True)
            body = self.encode_text("\n" + user_prompt, parse_special=False)
            post = self.encode_text("<|endofblock|><|role_assistant|><|content_thinking|><|endofblock|><|content_text|>", parse_special=True)
            return pre + vis + body + post
        if self.arch in ("lfm2", "lfm2moe"):
            pre = self.encode_text("<|startoftext|><|im_start|>user\n", parse_special=True)
            body = self.encode_text(user_prompt, parse_special=False)
            post = self.encode_text("<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            return pre + vis + body + post
        return vis + self.encode_text("\n" + user_prompt, parse_special=False)

    def prefill_and_generate(self, prompt_ids: list[int], max_tokens: int = 128,
                             *, image_start: float | None = None) -> dict[str, Any]:
        self.reset()
        t_prefill0 = time.perf_counter()
        self._write_all(("F " + " ".join(str(t) for t in prompt_ids) + "\n").encode("ascii"))
        fed = self._readline_str()
        fed_at = time.perf_counter()
        wall_prefill_ms = (fed_at - t_prefill0) * 1000.0
        parts = fed.split()
        if len(parts) < 4 or parts[0] != "@@FED":
            raise RuntimeError(f"Unexpected F reply: {fed!r}")
        engine_prefill_ms = float(parts[3])

        g_cmd = "G2" if self.has_g2 else "G"
        t_gen0 = time.perf_counter()
        first_tok_at: float | None = None
        self._write_all(f"{g_cmd} {max_tokens}\n".encode("ascii"))
        gen_ids: list[int] = []
        done_ms = 0.0
        saw_eos = False
        while True:
            line = self._readline_str()
            if line.startswith("@@TOK "):
                if first_tok_at is None:
                    first_tok_at = time.perf_counter()
                gen_ids.append(int(line.split()[1]))
            elif line.startswith("@@EOS "):
                saw_eos = True
            elif line.startswith("@@DONE"):
                dparts = line.split()
                if len(dparts) >= 3:
                    done_ms = float(dparts[2])
                break
            else:
                raise RuntimeError(f"Unexpected G reply line: {line!r}")

        done_at = time.perf_counter()
        wall_gen_ms = (done_at - t_gen0) * 1000.0
        first_tok_ms = (first_tok_at - t_gen0) * 1000.0 if first_tok_at is not None else None
        decode_ms = done_ms if done_ms > 0.0 else wall_gen_ms
        decode_tok_s = (len(gen_ids) / (decode_ms / 1000.0)) if decode_ms > 0 and gen_ids else 0.0
        arrival_to_fed_ms = round((fed_at - image_start) * 1000.0, 3) if image_start is not None else None
        arrival_to_first_token_ms = (
            round((first_tok_at - image_start) * 1000.0, 3)
            if first_tok_at is not None and image_start is not None else None
        )
        arrival_to_done_ms = (
            round((done_at - image_start) * 1000.0, 3) if image_start is not None else None
        )
        pure_decode_tok_s = round(decode_tok_s, 2) if (decode_ms > 0 and gen_ids) else None
        e2e_wall_output_tok_s = (
            round(len(gen_ids) / (arrival_to_done_ms / 1000.0), 2)
            if arrival_to_done_ms is not None and arrival_to_done_ms > 0.0 and gen_ids else None
        )
        return {
            "prompt_tokens": len(prompt_ids),
            "generated_ids": gen_ids,
            "generated_count": len(gen_ids),
            "saw_eos": saw_eos,
            "prefill_ms": round(engine_prefill_ms, 3),
            "wall_prefill_ms": round(wall_prefill_ms, 3),
            "first_token_overhead_ms": round(first_tok_ms, 3) if first_tok_ms is not None else None,
            "prefill_ttft_ms": round(engine_prefill_ms + first_tok_ms, 3) if first_tok_ms is not None else None,
            "arrival_to_fed_ms": arrival_to_fed_ms,
            "arrival_to_first_token_ms": arrival_to_first_token_ms,
            "arrival_to_done_ms": arrival_to_done_ms,
            "turn_wall_ms": arrival_to_done_ms,
            "cold_image_ttft_wall_ms": arrival_to_first_token_ms,
            "cold_image_turn_wall_ms": arrival_to_done_ms,
            "decode_ms": round(decode_ms, 3),
            "decode_tok_s": round(decode_tok_s, 2),
            "pure_decode_tok_s": pure_decode_tok_s,
            "e2e_wall_output_tok_s": e2e_wall_output_tok_s,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.close_shm_ring()
        except Exception:
            pass
        if getattr(self, "_transport", None) is not None:
            try:
                self._write_all(b"Q\n")
                self._readline_bytes(timeout_s=5.0)
            except Exception:
                pass
            finally:
                self._transport.close()
            return
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self._write_all(b"Q\n")
                    deadline = time.monotonic() + 15.0
                    while time.monotonic() < deadline:
                        raw = self._readline_bytes(timeout_s=max(0.1, deadline - time.monotonic()))
                        if not raw or raw.strip() == b"@@BYE":
                            break
                    self.proc.wait(timeout=15.0)
                except Exception:
                    if self.proc.poll() is None:
                        self.proc.terminate()
                        try:
                            self.proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            self.proc.kill()
                            self.proc.wait(timeout=5.0)
        finally:
            if self.proc is not None:
                for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            for th in (self._stdout_thread, self._stderr_thread):
                if th is not None and th.is_alive():
                    th.join(timeout=2.0)


def build_engine_serve_cmd(
    engine_bin: Path,
    model_path: str,
    vision_path: str,
    cards: str = "4",
    ctx: int = 8192,
    mode: str = "lossless",
    draft_path: str = "",
    spec_depth: int | None = None,
    dflash_path: str = "",
    mtp_depth: int | None = None,
    kv: str = "",
) -> list[str]:
    cmd = [str(engine_bin), "--model", model_path, "--ctx", str(ctx), "--slots", "1", "--mode", mode, "--serve"]
    if kv:
        cmd.extend(["--kv", kv])
    if vision_path:
        cmd.extend(["--vision", vision_path])
    if "," in cards:
        cmd.extend(["--cards", cards])
    else:
        cmd.extend(["--card", cards])
    if dflash_path:
        cmd.extend(["--dflash", dflash_path])
    if draft_path:
        cmd.extend(["--draft", draft_path])
    if mtp_depth is not None:
        cmd.extend(["--mtp", str(mtp_depth)])
    if spec_depth is not None:
        cmd.extend(["--spec", str(spec_depth)])
    return cmd


def _make_key(
    case_id: str,
    salt: int,
    *,
    width: int | None = None,
    height: int | None = None,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
) -> int:
    ms = _validate_max_slice_nums(max_slice_nums)
    if ms != MINICPMO_DEFAULT_MAX_SLICE_NUMS:
        dim_prefix = f"{width}x{height}:" if (width is not None and height is not None) else ""
        key_src = f"{dim_prefix}ms={ms}:{case_id}:{salt}"
    else:
        key_src = f"{case_id}:{salt}"
    digest = hashlib.sha256(key_src.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & ((1 << 29) - 1)


def _eval_case_quality(case: TestCaseImage, text: str) -> dict[str, Any]:
    if not text:
        return {}
    if case.case_id in ("ocr_512", "minicpmo_720p", "minicpmo_448x448", "vis_896"):
        return score_ocr(text, case.expected_tokens, reference_text=case.reference_text)
    if case.case_id in ("table_1024", "minicpmo_896x896"):
        return score_table_qa(text, case.expected_tokens, table_cells=case.table_cells, reference_text=case.reference_text)
    if case.case_id in ("browser_1080p", "minicpmo_1080p"):
        ocr_q = score_ocr(text, case.expected_tokens, reference_text=case.reference_text)
        target = next((b for b in case.buttons if b.label == case.target_button), None)
        ui_q = score_ui_grounding(text, target.bbox_px, width=case.width, height=case.height) if target else {}
        return {**ocr_q, **{f"ui_{k}": v for k, v in ui_q.items()}}
    return {}


def run_video_case(client: "EnginePipeClient", model_label: str, video: TestVideo,
                   max_tokens: int = 128, variant: str = "xmx",
                   max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
                   use_shm: bool = False) -> dict[str, Any]:
    """Frame-by-frame I/IS burst vs one native V block: encode ms, frames/s, vision KV tokens, TTFT, decode, recall."""
    ms = client.require_max_slice_nums_support(max_slice_nums)
    burst_rows = burst_tokens = 0
    burst_ms = 0.0
    for i, path in enumerate(video.frame_rgb_paths):
        vkey = _make_key(f"video-frame-{video.width}x{video.height}", 5000 + i,
                         width=video.width, height=video.height, max_slice_nums=ms)
        if use_shm:
            reg = client.register_shm_rgb(vkey, video.width, video.height, path.read_bytes(), max_slice_nums=ms)
        else:
            reg = client.register_image(vkey, video.width, video.height, path, max_slice_nums=ms)
        burst_rows += reg["rows"]
        burst_tokens += len(client.wrap_vision_ids(reg["ids"], chunk_counts=reg.get("chunk_counts")))
        burst_ms += reg["engine_encode_ms"]
    record: dict[str, Any] = {
        "model_label": model_label,
        "arch": client.arch,
        "variant": variant,
        "case": f"video_{video.n_frames}f_{video.width}x{video.height}",
        "n_frames": video.n_frames,
        "width": video.width,
        "height": video.height,
        "burst_vision_rows": burst_rows,
        "burst_vision_kv_tokens": burst_tokens,
        "burst_encode_ms": round(burst_ms, 3),
        "native_video": client.capabilities.get("video") == "1",
    }
    if not record["native_video"]:
        print(f"SKIPPED native V video for {model_label}: worker lacks @@CAP video=1 (I-burst numbers only)",
              file=sys.stderr, flush=True)
        record["skipped"] = "worker lacks @@CAP video=1"
        return record
    key = _make_key(f"video-{video.n_frames}x{video.width}x{video.height}", 7000)
    cold = client.register_video(key, video.n_frames, video.width, video.height, video.concat_rgb_path)
    warm = client.register_video(key, video.n_frames, video.width, video.height, video.concat_rgb_path)
    video_ids = client.wrap_vision_ids(cold["ids"])
    turn = client.prefill_and_generate(client.build_chat_prompt_ids(cold["ids"], video.prompt), max_tokens=max_tokens)
    text = client.decode_tokens(turn["generated_ids"])
    encode_ms = cold["engine_encode_ms"]
    record.update({
        "video_rows": cold["rows"],
        "video_vision_kv_tokens": len(video_ids),
        # Rows: encoder output only; KV tokens include each block's vision delimiters.
        "vision_row_reduction": round(burst_rows / cold["rows"], 3) if cold["rows"] else None,
        "kv_token_reduction": round(burst_tokens / len(video_ids), 3) if video_ids else None,
        "encode_cold_ms": encode_ms,
        "encode_warm_ms": warm["engine_encode_ms"],
        "encode_warm_cached": warm["cached"],
        "frames_per_s": round(video.n_frames * 1000.0 / encode_ms, 2) if encode_ms > 0 else 0.0,
        "prefill_ttft_ms": turn["prefill_ttft_ms"],
        "decode_ms": turn["decode_ms"],
        "decode_tok_s": turn["decode_tok_s"],
        "generated_ids": turn["generated_ids"],
        "generated_text": text,
        **score_video_temporal(text, video.labels),
    })
    return record


def run_pipe_suite(
    cmd: list[str],
    model_label: str,
    cases: list[TestCaseImage],
    env: dict[str, str] | None = None,
    variant: str = "xmx",
    max_tokens: int = 128,
    seq_burst: int = 4,
    timeout_s: float = 180.0,
    workdir: Path | None = None,
    video_frames: int = 0,
    video_size: int = 512,
    vision_framing: str = "",
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    adaptive: bool = False,
    use_shm: bool = False,
    shm_slot_count: int = 3,
    shm_ring_factory: Callable[..., Any] | None = None,
    client_factory: Callable[..., EnginePipeClient] | None = None,
) -> dict[str, Any]:
    """Run cold/warm encode, 12-stage E2E timing, prefill/decode, and seq4 burst via `b70_engine --serve`."""
    ms = _validate_max_slice_nums(max_slice_nums)
    transport_label = "shm" if use_shm else "legacy_file"
    results: list[dict[str, Any]] = []
    video_runs: list[dict[str, Any]] = []
    if client_factory is not None:
        client = client_factory(cmd, env=env, timeout_s=timeout_s, vision_framing=vision_framing)
    else:
        client = EnginePipeClient(cmd, env=env, timeout_s=timeout_s, vision_framing=vision_framing)
    try:
        # Fail closed BEFORE allocating SHM or sending ANY SR/I/IS command!
        client.require_max_slice_nums_support(ms)
        if use_shm:
            client.require_shm_ring_support()
            max_payload = max((c.width * c.height * 3 for c in cases), default=1920 * 1080 * 3)
            if video_frames > 0:
                max_payload = max(max_payload, video_size * video_size * 3)
            client.open_shm_ring(
                slot_payload_bytes=max_payload,
                slot_count=shm_slot_count,
                ring_factory=shm_ring_factory,
            )

        for idx, case in enumerate(cases):
            key = _make_key(case.case_id, 1000 + idx, width=case.width, height=case.height, max_slice_nums=ms)
            frame_arrival = time.perf_counter()

            # Real client-side prep timings (never fabricated)
            encoded_bytes = case.image_path.read_bytes()
            t_hc0 = time.perf_counter()
            _ = hashlib.sha256(encoded_bytes).hexdigest()
            sha256_client_ms = (time.perf_counter() - t_hc0) * 1000.0

            t_dec0 = time.perf_counter()
            rgb_bytes = _decode_image_bytes(encoded_bytes, case.mime_type, case.width, case.height)
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

            t_hr0 = time.perf_counter()
            _ = hashlib.sha256(rgb_bytes).hexdigest()
            sha256_rgb_ms = (time.perf_counter() - t_hr0) * 1000.0

            stderr_off = client.stderr_offset()
            ipc_tempfile_ms: float | None = None
            shm_publish_ms: float | None = None
            if use_shm:
                cold = client.register_shm_rgb(key, case.width, case.height, rgb_bytes, max_slice_nums=ms)
                shm_publish_ms = cold["shm_publish_ms"]
                ipc_tempfile_ms = None
            else:
                stage_dir = resolve_image_workdir(workdir) if workdir is not None else case.rgb_path.parent
                t_ipc0 = time.perf_counter()
                fd, tmp_rgb_name = tempfile.mkstemp(suffix=".rgb", prefix=f"bench-{case.case_id}-", dir=str(stage_dir))
                tmp_rgb_path = Path(tmp_rgb_name)
                try:
                    with os.fdopen(fd, "wb") as f_rgb:
                        f_rgb.write(rgb_bytes)
                    ipc_tempfile_ms = (time.perf_counter() - t_ipc0) * 1000.0
                    cold = client.register_image(key, case.width, case.height, tmp_rgb_path, max_slice_nums=ms)
                finally:
                    try:
                        tmp_rgb_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            prompt_ids = client.build_chat_prompt_ids(
                cold["ids"], case.prompt, chunk_counts=cold.get("chunk_counts") or None
            )
            turn = client.prefill_and_generate(prompt_ids, max_tokens=max_tokens, image_start=frame_arrival)
            case_prof = parse_b70_prof(client.stderr_since(stderr_off))
            prof_st = case_prof["stage_timers"]

            # Probe cache reuse separately with the SAME key & max_slice_nums so it cannot contaminate cold timing.
            if use_shm:
                warm = client.register_shm_rgb(key, case.width, case.height, rgb_bytes, max_slice_nums=ms)
            else:
                warm = client.register_image(key, case.width, case.height, case.rgb_path, max_slice_nums=ms)
            text = client.decode_tokens(turn["generated_ids"])
            qual = _eval_case_quality(case, text)

            # Sequential N-frame burst (distinct frames with same WxH & max_slice_nums)
            burst_frames: list[TestCaseImage] = []
            burst_cold_ms: list[float] = []
            burst_effective_slices: list[int | None] = []
            burst_ids: list[int] = []
            t_burst_enc0 = time.perf_counter()
            try:
                for b_idx in range(seq_burst):
                    b_key = _make_key(
                        case.case_id, 2000 + idx * 32 + b_idx,
                        width=case.width, height=case.height, max_slice_nums=ms,
                    )
                    if use_shm:
                        if b_idx == 0:
                            b_rgb = rgb_bytes
                        else:
                            mut = bytearray(rgb_bytes)
                            _apply_nonce_pixel(mut, case.width, case.height, b_idx + 1)
                            b_rgb = bytes(mut)
                        b_reg = client.register_shm_rgb(b_key, case.width, case.height, b_rgb, max_slice_nums=ms)
                    else:
                        b_case = case if b_idx == 0 else generate_test_image(case.case_id, workdir=workdir, nonce=b_idx + 1, tag="burst")
                        if b_idx > 0:
                            burst_frames.append(b_case)
                        b_reg = client.register_image(b_key, b_case.width, b_case.height, b_case.rgb_path, max_slice_nums=ms)
                    burst_cold_ms.append(b_reg["engine_encode_ms"])
                    burst_effective_slices.append(b_reg["effective_slice_count"])
                    burst_ids.extend(client.wrap_vision_ids(b_reg["ids"], chunk_counts=b_reg.get("chunk_counts") or None))
                burst_enc_wall_ms = (time.perf_counter() - t_burst_enc0) * 1000.0
                burst_prompt = burst_ids + client.encode_text("\nSummarize all frames.", parse_special=False)
                burst_turn = client.prefill_and_generate(burst_prompt, max_tokens=min(32, max_tokens))
            finally:
                for bf in burst_frames:
                    for p in (bf.rgb_path, bf.image_path):
                        try:
                            p.unlink(missing_ok=True)
                        except OSError:
                            pass

            encode_cold_ms = cold["engine_encode_ms"]
            encode_img_per_s = round(1000.0 / encode_cold_ms, 2) if encode_cold_ms > 0 else 0.0
            seq_enc_sum_ms = sum(burst_cold_ms)
            seq_enc_ms = seq_enc_sum_ms if seq_enc_sum_ms > 0 else burst_enc_wall_ms
            seq4_img_per_s = round(seq_burst * 1000.0 / seq_enc_ms, 2) if seq_enc_ms > 0 else 0.0
            # Compatibility with existing receipts: this is a stage sum, not wall time.
            post_image_ttft_ms = turn["prefill_ttft_ms"]
            total_turn_ms = (
                round(encode_cold_ms + post_image_ttft_ms + turn["decode_ms"], 3)
                if post_image_ttft_ms is not None else None
            )

            is_cached: bool = bool(cold["cached"])
            prefill_chunks_ms = prof_st["thinker_prefill_chunks_ms"]
            if prefill_chunks_ms is None and turn.get("prefill_ms") is not None:
                prefill_chunks_ms = turn["prefill_ms"]

            turn_wall_ms = turn["arrival_to_done_ms"] if not is_cached else None
            stage_timers = StageTimerBreakdown(
                decode_ms=decode_ms,
                sha256_client_ms=sha256_client_ms,
                sha256_rgb_ms=sha256_rgb_ms,
                ipc_tempfile_ms=ipc_tempfile_ms,
                shm_publish_ms=shm_publish_ms,
                pil_bicubic_resize_slice_norm_ms=prof_st["pil_bicubic_resize_slice_norm_ms"],
                patchify_hwc_ms=prof_st["patchify_hwc_ms"],
                index_upload_ms=prof_st["index_upload_ms"],
                vit_gpu_ms=prof_st["vit_gpu_ms"],
                d2h_h2d_handoff_ms=prof_st["d2h_h2d_handoff_ms"],
                registration_ms=prof_st["registration_ms"],
                thinker_prefill_chunks_ms=prefill_chunks_ms,
                arrival_to_fed_ms=turn["arrival_to_fed_ms"] if not is_cached else None,
                arrival_to_first_token_ms=turn["arrival_to_first_token_ms"] if not is_cached else None,
                arrival_to_done_ms=turn_wall_ms,
                thinker_prefill_chunk_list_ms=prof_st["thinker_prefill_chunk_list_ms"],
            ).to_dict()

            eff_chunks = cold["effective_chunks"]
            eff_slice_count = cold["effective_slice_count"]
            frame_scope = classify_frame_scope(
                cached=is_cached,
                max_slice_nums=ms,
                adaptive=adaptive,
                effective_chunks=eff_chunks,
                effective_slice_count=eff_slice_count,
            )
            scope_reason = _scope_qualification_reason(
                cached=is_cached,
                max_slice_nums=ms,
                adaptive=adaptive,
                effective_chunks=eff_chunks,
                effective_slice_count=eff_slice_count,
            )
            scope_fps = compute_scope_fps(
                stage_timers,
                encode_cold_ms=encode_cold_ms if not is_cached else None,
                turn_wall_ms=turn_wall_ms,
            )

            results.append({
                "model_label": model_label,
                "arch": client.arch,
                "vision_framing": client.vision_framing or None,
                "transport": transport_label,
                "variant": variant,
                "resolution_id": case.case_id,
                "width": case.width,
                "height": case.height,
                "vision_rows": cold["rows"],
                "chunk_counts": cold.get("chunk_counts", []),
                "requested_max_slice_nums": ms,
                "max_slice_nums": ms,
                "effective_chunks": eff_chunks,
                "effective_slice_count": eff_slice_count,
                "warm_effective_chunks": warm["effective_chunks"],
                "burst_effective_slice_counts": burst_effective_slices,
                "frame_scope": frame_scope,
                "scope_qualification_reason": scope_reason,
                "cached": is_cached,
                "adaptive": bool(adaptive),
                "encode_cold_ms": encode_cold_ms,
                "encode_warm_ms": warm["engine_encode_ms"],
                "encode_warm_cached": warm["cached"],
                "encode_img_per_s": encode_img_per_s,
                "prefill_ttft_ms": post_image_ttft_ms,
                "cold_image_ttft_wall_ms": turn["cold_image_ttft_wall_ms"] if not is_cached else None,
                "cold_image_turn_wall_ms": turn_wall_ms,
                "turn_wall_ms": turn_wall_ms,
                "decode_ms": turn["decode_ms"],
                "decode_tok_s": turn["decode_tok_s"],
                "pure_decode_tok_s": turn["pure_decode_tok_s"],
                "e2e_wall_output_tok_s": turn["e2e_wall_output_tok_s"] if not is_cached else None,
                "total_turn_ms": total_turn_ms,
                "seq_burst_frames": seq_burst,
                "seq4_img_per_s": seq4_img_per_s,
                "seq_burst_frame1_ms": round(burst_cold_ms[0], 3) if burst_cold_ms else None,
                "seq_burst_reuse_avg_ms": round(statistics.mean(burst_cold_ms[1:]), 3) if len(burst_cold_ms) > 1 else None,
                "seq_burst_prefill_ttft_ms": burst_turn["prefill_ttft_ms"],
                "stage_timers": stage_timers,
                **scope_fps,
                "generated_ids": turn["generated_ids"],
                "generated_text": text,
                **qual,
            })
        if video_frames > 0:
            video = generate_test_video(video_frames, video_size, video_size, workdir=workdir)
            try:
                video_runs.append(run_video_case(client, model_label, video, max_tokens=max_tokens, variant=variant,
                                                 max_slice_nums=ms, use_shm=use_shm))
            finally:
                for path in (*video.frame_rgb_paths, video.concat_rgb_path):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
    finally:
        client.close()
    prof = parse_b70_prof(client.stderr_text())

    out = {
        "model_label": model_label,
        "arch": client.arch,
        "vision_framing": client.vision_framing or None,
        "transport": transport_label,
        "variant": variant,
        "requested_max_slice_nums": ms,
        "capabilities": client.capabilities,
        "ready": client.ready_info,
        "prof_stages": prof,
        "scope_summary": summarize_scope_metrics(results),
        "runs": results,
    }
    if video_frames > 0:
        out["video_runs"] = video_runs
    return out


def compare_xmx_vs_simt(simt_res: dict[str, Any], xmx_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify exact greedy token IDs parity and compute speedups between SIMT and XMX runs."""
    by_case_simt = {r["resolution_id"]: r for r in simt_res["runs"]}
    comparisons: list[dict[str, Any]] = []
    for rx in xmx_res["runs"]:
        cid = rx["resolution_id"]
        rs = by_case_simt.get(cid)
        if rs is None:
            continue
        ids_s = rs.get("generated_ids", [])
        ids_x = rx.get("generated_ids", [])
        parity = ids_s == ids_x
        mismatch_idx = next((i for i, (a, b) in enumerate(zip(ids_s, ids_x)) if a != b), None)
        if mismatch_idx is None and len(ids_s) != len(ids_x):
            mismatch_idx = min(len(ids_s), len(ids_x))
        vit_speedup = round(rs["encode_cold_ms"] / rx["encode_cold_ms"], 2) if rx["encode_cold_ms"] > 0 else None
        simt_ttft, xmx_ttft = rs["prefill_ttft_ms"], rx["prefill_ttft_ms"]
        ttft_speedup = round(simt_ttft / xmx_ttft, 2) if simt_ttft is not None and xmx_ttft else None
        rx["xmx_token_parity"] = parity
        rx["vit_speedup_vs_simt"] = vit_speedup
        comparisons.append({
            "model_label": rx["model_label"],
            "resolution_id": cid,
            "token_parity": parity,
            "first_mismatch_idx": mismatch_idx,
            "simt_encode_cold_ms": rs["encode_cold_ms"],
            "xmx_encode_cold_ms": rx["encode_cold_ms"],
            "vit_speedup": vit_speedup,
            "simt_prefill_ttft_ms": rs["prefill_ttft_ms"],
            "xmx_prefill_ttft_ms": rx["prefill_ttft_ms"],
            "ttft_speedup": ttft_speedup,
        })
    return comparisons


# --------------------------------------------------------------------------- HTTP /v1/chat/completions mode

def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 180.0) -> tuple[dict[str, Any], float]:
    parsed = urlsplit(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    path = base_path if base_path.endswith("/v1/chat/completions") else f"{base_path}/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    t0 = time.perf_counter()
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Connection": "close"})
        resp = conn.getresponse()
        raw = resp.read()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status} from {path}: {raw.decode('utf-8', errors='replace')}")
        return json.loads(raw.decode("utf-8")), elapsed_ms
    finally:
        conn.close()


def _image_to_data_url(case: TestCaseImage) -> str:
    b64 = base64.b64encode(case.image_path.read_bytes()).decode("ascii")
    return f"data:{case.mime_type};base64,{b64}"


def _build_http_vision_payload(
    *,
    model_name: str,
    data_url: str,
    detail: str,
    prompt: str,
    max_tokens: int,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    explicit_max_slice_nums: bool = False,
) -> dict[str, Any]:
    ms = _validate_max_slice_nums(max_slice_nums)
    payload: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url, "detail": detail}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    if ms != MINICPMO_DEFAULT_MAX_SLICE_NUMS or explicit_max_slice_nums:
        payload["max_slice_nums"] = ms
    return payload


def _extract_http_cached_tristate(resp: dict[str, Any]) -> bool | None:
    """Return True/False only when server explicitly reports cache state; else None (unknown)."""
    raw = resp.get("cached")
    if isinstance(raw, bool):
        return raw
    if isinstance(resp.get("cache_status"), str):
        cs = resp["cache_status"].strip().lower()
        if cs in ("hit", "cached", "warm"):
            return True
        if cs in ("miss", "fresh", "cold"):
            return False
    return None


def run_http_suite(
    server_url: str,
    model_label: str,
    cases: list[TestCaseImage],
    model_name: str = "arcane",
    detail: str = "high",
    max_tokens: int = 128,
    concurrency: int = 1,
    helper_probe: bool = False,
    timeout_s: float = 180.0,
    workdir: Path | None = None,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    adaptive: bool = False,
    explicit_max_slice_nums: bool = False,
    http_post_fn: Callable[[str, dict[str, Any], float], tuple[dict[str, Any], float]] | None = None,
) -> dict[str, Any]:
    """Benchmark OpenAI `/v1/chat/completions` (native vision, replicas parallel img/s, and helper cache)."""
    ms = _validate_max_slice_nums(max_slice_nums)
    post_fn = _http_post_json if http_post_fn is None else http_post_fn
    runs: list[dict[str, Any]] = []
    for case in cases:
        data_url = _image_to_data_url(case)
        t_hc0 = time.perf_counter()
        _ = hashlib.sha256(data_url.encode("utf-8")).hexdigest()
        sha256_client_ms = (time.perf_counter() - t_hc0) * 1000.0

        payload = _build_http_vision_payload(
            model_name=model_name,
            data_url=data_url,
            detail=detail,
            prompt=case.prompt,
            max_tokens=max_tokens,
            max_slice_nums=ms,
            explicit_max_slice_nums=explicit_max_slice_nums,
        )
        # Fail closed cleanly on HTTP 400+ (never silently swallow or retry with max_slice_nums=9).
        resp, turn_ms = post_fn(server_url, payload, timeout_s)
        msg = ((resp.get("choices") or [{}])[0].get("message") or {})
        text = msg.get("content") or ""
        usage = resp.get("usage") or {}
        comp_tokens = int(usage.get("completion_tokens") or 0)
        qual = _eval_case_quality(case, text)

        # Separate honest output token throughput: E2E wall vs decode-only (never relabel wall as pure decode!).
        turn_wall_ms = round(turn_ms, 3) if turn_ms > 0.0 else None
        e2e_wall_output_tok_s = (
            round(comp_tokens / (turn_wall_ms / 1000.0), 2)
            if turn_wall_ms is not None and turn_wall_ms > 0.0 and comp_tokens > 0 else None
        )
        srv_timers = resp.get("stage_timers") if isinstance(resp.get("stage_timers"), dict) else {}
        timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
        srv_decode_ms = (
            resp.get("decode_ms")
            if isinstance(resp.get("decode_ms"), (int, float))
            else (timings.get("predicted_ms") if isinstance(timings.get("predicted_ms"), (int, float)) else None)
        )
        pure_decode_tok_s = (
            round(comp_tokens / (float(srv_decode_ms) / 1000.0), 2)
            if isinstance(srv_decode_ms, (int, float)) and float(srv_decode_ms) > 0.0 and comp_tokens > 0
            else None
        )

        # Only extract server-reported stage timers & slice metadata if genuinely present; never fabricate.
        eff_chunks, eff_slice_count = _extract_effective_slice_metadata(
            resp.get("effective_chunks", resp.get("chunk_counts", resp.get("vision_chunks"))),
            resp.get("effective_slice_count"),
        )
        srv_done_ms = srv_timers.get("arrival_to_done_ms")
        eff_done_ms = srv_done_ms if isinstance(srv_done_ms, (int, float)) and srv_done_ms > 0.0 else turn_wall_ms
        stage_timers = StageTimerBreakdown(
            decode_ms=srv_timers.get("decode_ms"),
            sha256_client_ms=sha256_client_ms,
            sha256_rgb_ms=srv_timers.get("sha256_rgb_ms"),
            ipc_tempfile_ms=srv_timers.get("ipc_tempfile_ms"),
            shm_publish_ms=srv_timers.get("shm_publish_ms"),
            pil_bicubic_resize_slice_norm_ms=srv_timers.get("pil_bicubic_resize_slice_norm_ms"),
            patchify_hwc_ms=srv_timers.get("patchify_hwc_ms"),
            index_upload_ms=srv_timers.get("index_upload_ms"),
            vit_gpu_ms=srv_timers.get("vit_gpu_ms"),
            d2h_h2d_handoff_ms=srv_timers.get("d2h_h2d_handoff_ms"),
            registration_ms=srv_timers.get("registration_ms"),
            thinker_prefill_chunks_ms=srv_timers.get("thinker_prefill_chunks_ms"),
            arrival_to_fed_ms=srv_timers.get("arrival_to_fed_ms"),
            arrival_to_first_token_ms=srv_timers.get("arrival_to_first_token_ms"),
            arrival_to_done_ms=eff_done_ms,
            thinker_prefill_chunk_list_ms=srv_timers.get("thinker_prefill_chunk_list_ms"),
        ).to_dict()

        # Tri-state cached (True / False / None=unknown — NEVER coerce missing to False!)
        is_cached: bool | None = _extract_http_cached_tristate(resp)
        frame_scope = classify_frame_scope(
            cached=is_cached,
            max_slice_nums=ms,
            adaptive=adaptive,
            effective_chunks=eff_chunks,
            effective_slice_count=eff_slice_count,
        )
        scope_reason = _scope_qualification_reason(
            cached=is_cached,
            max_slice_nums=ms,
            adaptive=adaptive,
            effective_chunks=eff_chunks,
            effective_slice_count=eff_slice_count,
        )
        srv_encode_ms = resp.get("encode_cold_ms") if isinstance(resp.get("encode_cold_ms"), (int, float)) else None
        scope_fps = compute_scope_fps(
            stage_timers,
            encode_cold_ms=float(srv_encode_ms) if srv_encode_ms is not None and is_cached is not True else None,
            turn_wall_ms=turn_wall_ms if is_cached is not True else None,
        )

        parallel_img_per_s = None
        if concurrency > 1:
            n_reqs = max(concurrency * 2, 4)
            t_par0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = [pool.submit(post_fn, server_url, payload, timeout_s) for _ in range(n_reqs)]
                for f in as_completed(futs):
                    f.result()
            par_s = time.perf_counter() - t_par0
            parallel_img_per_s = round(n_reqs / par_s, 2) if par_s > 0 else None

        helper_cold_ms = None
        helper_warm_ms = None
        helper_speedup = None
        if helper_probe:
            cold_case = generate_test_image(case.case_id, workdir=workdir, nonce=7, tag="helper")
            try:
                cold_url = _image_to_data_url(cold_case)
                p1 = _build_http_vision_payload(
                    model_name=model_name,
                    data_url=cold_url,
                    detail=detail,
                    prompt=case.prompt,
                    max_tokens=min(64, max_tokens),
                    max_slice_nums=ms,
                    explicit_max_slice_nums=explicit_max_slice_nums,
                )
                p2 = _build_http_vision_payload(
                    model_name=model_name,
                    data_url=cold_url,
                    detail=detail,
                    prompt="Confirm the main identifier or button shown in the image.",
                    max_tokens=min(64, max_tokens),
                    max_slice_nums=ms,
                    explicit_max_slice_nums=explicit_max_slice_nums,
                )
                _, helper_cold_ms = post_fn(server_url, p1, timeout_s)
                _, helper_warm_ms = post_fn(server_url, p2, timeout_s)
                helper_cold_ms = round(helper_cold_ms, 2)
                helper_warm_ms = round(helper_warm_ms, 2)
                helper_speedup = round(helper_cold_ms / helper_warm_ms, 2) if helper_warm_ms > 0 else None
            finally:
                for p in (cold_case.rgb_path, cold_case.image_path):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass

        runs.append({
            "model_label": model_label,
            "variant": f"http_c{concurrency}" + ("_helper" if helper_probe else ""),
            "resolution_id": case.case_id,
            "width": case.width,
            "height": case.height,
            "requested_max_slice_nums": ms,
            "max_slice_nums": ms,
            "effective_chunks": eff_chunks,
            "effective_slice_count": eff_slice_count,
            "frame_scope": frame_scope,
            "scope_qualification_reason": scope_reason,
            "cached": is_cached,
            "adaptive": bool(adaptive),
            "turn_wall_ms": turn_wall_ms,
            "total_turn_ms": round(turn_ms, 2),
            "completion_tokens": comp_tokens,
            "decode_tok_s": pure_decode_tok_s,
            "pure_decode_tok_s": pure_decode_tok_s,
            "e2e_wall_output_tok_s": e2e_wall_output_tok_s,
            "parallel_img_per_s": parallel_img_per_s,
            "helper_cold_ms": helper_cold_ms,
            "helper_warm_ms": helper_warm_ms,
            "helper_cache_speedup": helper_speedup,
            "stage_timers": stage_timers,
            **scope_fps,
            "generated_text": text,
            **qual,
        })

    return {
        "model_label": model_label,
        "server_url": server_url,
        "concurrency": concurrency,
        "helper_probe": helper_probe,
        "requested_max_slice_nums": ms,
        "scope_summary": summarize_scope_metrics(runs),
        "runs": runs,
    }


# --------------------------------------------------------------------------- reporting

def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary table from a benchmark report (incl. #790/#795 FPS & 12-stage timers)."""
    lines = [
        f"## Arcane Vision Benchmark Summary (`{report.get('mode', 'unknown')}`)",
        "",
        "| Model | Variant | Res | Cold ViT (ms) | Warm ViT (ms) | img/s | Post-image pipe TTFT (ms) | Cold image → first token, wall (ms) | Pure Decode tok/s | E2E Wall Output tok/s | Seq4 img/s | Par img/s | OCR / QA | UI Hit |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _fmt(v: Any, suffix: str = "") -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.1f}{suffix}"
        return f"{v}{suffix}"

    def _fmt_ms(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, (int, float)):
            return f"{float(v):.2f}"
        return str(v)

    def _fmt_fps_denom(fps: Any, denom: Any) -> str:
        if fps is None:
            return "-"
        fps_s = f"{float(fps):.2f}"
        return f"{fps_s} (`{denom}`)" if denom else fps_s

    runs = report.get("runs", [])
    for r in runs:
        qa = r.get("table_qa_accuracy", r.get("ocr_recall"))
        qa_str = f"{qa * 100:.0f}%" if isinstance(qa, (int, float)) else "-"
        ui = r.get("ui_hit_rate")
        ui_str = f"{ui * 100:.0f}%" if isinstance(ui, (int, float)) else "-"
        pure_dec = r.get("pure_decode_tok_s", r.get("decode_tok_s"))
        lines.append(
            f"| {r.get('model_label', '-')} | {r.get('variant', '-')} | {r.get('resolution_id', '-')} | "
            f"{_fmt(r.get('encode_cold_ms'))} | {_fmt(r.get('encode_warm_ms'))} | {_fmt(r.get('encode_img_per_s'))} | "
            f"{_fmt(r.get('prefill_ttft_ms'))} | {_fmt(r.get('cold_image_ttft_wall_ms'))} | "
            f"{_fmt(pure_dec)} | {_fmt(r.get('e2e_wall_output_tok_s'))} | "
            f"{_fmt(r.get('seq4_img_per_s'))} | {_fmt(r.get('parallel_img_per_s'))} | {qa_str} | {ui_str} |"
        )

    # #790/#795 Scope FPS Breakdown (strictly separated by frame_scope, never conflating any of the FPS metrics)
    if runs:
        grouped: dict[str, list[dict[str, Any]]] = {s: [] for s in FRAME_SCOPES}
        for r in runs:
            scope = r.get("frame_scope") or classify_frame_scope(
                cached=r.get("cached", None),
                max_slice_nums=int(r.get("requested_max_slice_nums", r.get("max_slice_nums", MINICPMO_DEFAULT_MAX_SLICE_NUMS))),
                adaptive=bool(r.get("adaptive", False)),
                effective_chunks=r.get("effective_chunks"),
                effective_slice_count=r.get("effective_slice_count"),
            )
            grouped.setdefault(scope, []).append(r)

        lines.extend([
            "",
            "### #790 Scope FPS Breakdown (Unconflated)",
            "",
            "| Scope | Model | Res | Req / Eff Slices | ViT-GPU FPS | Image-Encode FPS | Raw-Frame E2E FPS (arrival->@@FED) | TTFT FPS (arrival->1st_tok) | Committed Turn FPS (arrival->DONE) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for scope_name in FRAME_SCOPES:
            for r in grouped.get(scope_name, []):
                req_ms = r.get("requested_max_slice_nums", r.get("max_slice_nums", MINICPMO_DEFAULT_MAX_SLICE_NUMS))
                eff_sc = r.get("effective_slice_count")
                slice_col = f"{req_ms} / {'-' if eff_sc is None else eff_sc}"
                lines.append(
                    f"| `{scope_name}` | {r.get('model_label', '-')} | {r.get('resolution_id', '-')} | "
                    f"{slice_col} | "
                    f"{_fmt_fps_denom(r.get('vit_gpu_fps'), r.get('vit_gpu_fps_denom'))} | "
                    f"{_fmt_fps_denom(r.get('image_encode_fps'), r.get('image_encode_fps_denom'))} | "
                    f"{_fmt_fps_denom(r.get('raw_frame_e2e_fps'), r.get('raw_frame_e2e_fps_denom'))} | "
                    f"{_fmt_fps_denom(r.get('ttft_fps'), r.get('ttft_fps_denom'))} | "
                    f"{_fmt_fps_denom(r.get('committed_turn_fps'), r.get('committed_turn_fps_denom'))} |"
                )

    # Full E2E Stage-Timer Breakdown table
    staged_runs = [r for r in runs if isinstance(r.get("stage_timers"), dict)]
    if staged_runs:
        lines.extend([
            "",
            "### E2E Stage-Timer Breakdown (ms)",
            "",
            "| Model | Res | decode | sha256_cli | sha256_rgb | ipc_tmp | shm_pub | resize_slice_norm | patchify_hwc | idx_up | vit_gpu | d2h_h2d | reg | prefill_chunks | arrival->FED | arrival->1st_tok | arrival->DONE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in staged_runs:
            st = r["stage_timers"]
            lines.append(
                f"| {r.get('model_label', '-')} | {r.get('resolution_id', '-')} | "
                f"{_fmt_ms(st.get('decode_ms'))} | {_fmt_ms(st.get('sha256_client_ms'))} | "
                f"{_fmt_ms(st.get('sha256_rgb_ms'))} | {_fmt_ms(st.get('ipc_tempfile_ms'))} | "
                f"{_fmt_ms(st.get('shm_publish_ms'))} | "
                f"{_fmt_ms(st.get('pil_bicubic_resize_slice_norm_ms'))} | {_fmt_ms(st.get('patchify_hwc_ms'))} | "
                f"{_fmt_ms(st.get('index_upload_ms'))} | {_fmt_ms(st.get('vit_gpu_ms'))} | "
                f"{_fmt_ms(st.get('d2h_h2d_handoff_ms'))} | {_fmt_ms(st.get('registration_ms'))} | "
                f"{_fmt_ms(st.get('thinker_prefill_chunks_ms'))} | {_fmt_ms(st.get('arrival_to_fed_ms'))} | "
                f"{_fmt_ms(st.get('arrival_to_first_token_ms'))} | {_fmt_ms(st.get('arrival_to_done_ms'))} |"
            )

    comps = report.get("comparisons") or []
    if comps:
        lines.extend(["", "### XMX vs SIMT Parity & Speedup", "",
                      "| Model | Res | Token Parity | SIMT (ms) | XMX (ms) | ViT Speedup | Post-image pipe TTFT Speedup |",
                      "|---|---|---|---:|---:|---:|---:|"])
        for c in comps:
            lines.append(
                f"| {c['model_label']} | {c['resolution_id']} | {'PASS' if c['token_parity'] else 'FAIL'} | "
                f"{_fmt(c['simt_encode_cold_ms'])} | {_fmt(c['xmx_encode_cold_ms'])} | "
                f"{_fmt(c['vit_speedup'], 'x')} | {_fmt(c['ttft_speedup'], 'x')} |"
            )
    videos = report.get("video_runs") or []
    if videos:
        lines.extend(["", "### Native V Video vs Frame-by-Frame I Burst", "",
                      "| Model | Clip | V encode (ms) | frames/s | KV tokens V / I-burst | Reduction | TTFT (ms) | "
                      "Decode tok/s | Temporal recall |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for v in videos:
            if v.get("skipped"):
                lines.append(f"| {v['model_label']} | {v['case']} | SKIPPED: {v['skipped']} | - | "
                             f"- / {v['burst_vision_kv_tokens']} | - | - | - | - |")
                continue
            recall = v.get("temporal_recall")
            lines.append(
                f"| {v['model_label']} | {v['case']} | {_fmt(v.get('encode_cold_ms'))} | {_fmt(v.get('frames_per_s'))} | "
                f"{v.get('video_vision_kv_tokens')} / {v.get('burst_vision_kv_tokens')} | "
                f"{_fmt(v.get('kv_token_reduction'), 'x')} | {_fmt(v.get('prefill_ttft_ms'))} | "
                f"{_fmt(v.get('decode_tok_s'))} | {f'{recall * 100:.0f}%' if isinstance(recall, (int, float)) else '-'} |"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- self-test & dry-run

_MOCK_ENGINE_CODE = r"""
import sys, time
print("@@CAP g2=1 sampling=1 host_cache=0 vision=1 video=1 wide_mask=0 slot_chunk=0 lookup=0", flush=True)
print("@@READY arch=qwen35 ctx=8192 kv=f16 vocab=151936 eos=151645 tp=1 slots=1 mtp=0 tok=1", flush=True)
seen = set()
last_ids = []
last_visual = "I"
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    parts = line.split()
    cmd = parts[0]
    if cmd == "Q":
        print("@@BYE", flush=True)
        break
    elif cmd == "I":
        key, w, h, path = int(parts[1]), int(parts[2]), int(parts[3]), parts[4]
        with open(path, "rb") as f:
            data = f.read()
        assert len(data) == w * h * 3, f"bad rgb size {len(data)}"
        cached = key in seen
        seen.add(key)
        rows = max(4, (w * h) // (32 * 32))
        sec = 0.002 if cached else (0.015 if w <= 512 else (0.032 if w <= 1024 else 0.055))
        last_visual = "I"
        print(f"@@IMG {key} {rows} 160000 {sec:.4f}{' cached' if cached else ''}", flush=True)
    elif cmd == "V":
        key, n, w, h, path = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]
        with open(path, "rb") as f:
            data = f.read()
        assert len(data) == n * w * h * 3, f"bad video rgb size {len(data)}"
        cached = key in seen
        seen.add(key)
        # Temporal patch 2: two frames share one set of merged rows.
        rows = max(4, (w * h) // (32 * 32)) * ((n + 1) // 2)
        sec = 0.002 if cached else 0.012 * n
        last_visual = "V"
        print(f"@@IMG {key} {rows} 170000 {sec:.4f}{' cached' if cached else ''}", flush=True)
    elif cmd == "E" or cmd == "E0":
        hx = parts[1] if len(parts) > 1 else ""
        txt = bytes.fromhex(hx).decode("utf-8", errors="replace")
        if txt in ("<|vision_start|>", "<|vision_end|>"):
            print("@@IDS 151652", flush=True)
        else:
            print("@@IDS 10 11 12", flush=True)
    elif cmd == "D" and last_visual == "V":
        out = "Frame 1 STEP-1: INIT, frame 2 STEP-2: LOAD, frame 3 STEP-3: DPAS, frame 4 STEP-4: DONE; the ball moves right."
        print("@@TEXT " + out.encode("utf-8").hex(), flush=True)
    elif cmd == "D":
        out = 'INV-2026-8472 $1,391.50 compute_dpas_tile(M=64, K=4304) 473.4 592.3 4833.0 107.4 {"url":"https://neural.download/arcane","x":1340,"y":740} Deploy Model'
        print("@@TEXT " + out.encode("utf-8").hex(), flush=True)
    elif cmd == "R":
        print("@@OK", flush=True)
    elif cmd == "F":
        n = len(parts) - 1
        print(f"@@FED {n} 42 12.50", flush=True)
    elif cmd in ("G", "G2"):
        for t in (42, 43, 44, 45):
            print(f"@@TOK {t}", flush=True)
        print("@@DONE 4 10.00", flush=True)
print("[B70_PROF:qwen35_vision] image_d2h bytes=1048576 gpu_us=1250.000", file=sys.stderr, flush=True)
"""


class _InMemoryMiniCpmOPipeTransport:
    """Strictly offline, zero-subprocess, zero-socket fake `b70_engine --serve` pipe for `--self-test`."""

    SPECIAL_IDS: dict[str, int] = {
        "<image>": 248001,
        "</image>": 248002,
        "<slice>": 248003,
        "</slice>": 248004,
        "<|vision_start|>": 151652,
        "<|vision_end|>": 151653,
    }

    def __init__(
        self,
        *,
        max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
        advertise_max_slice_nums: bool = True,
        advertise_shm_ring: bool = False,
        emit_chunks: bool = True,
        ignore_wire_max_slices: bool = False,
        override_chunks_for_test: list[int] | None = None,
    ) -> None:
        self.max_slice_nums = max_slice_nums
        self.advertise_max_slice_nums = advertise_max_slice_nums
        self.advertise_shm_ring = advertise_shm_ring
        self.emit_chunks = emit_chunks
        self.ignore_wire_max_slices = ignore_wire_max_slices
        self.override_chunks_for_test = list(override_chunks_for_test) if override_chunks_for_test is not None else None
        cap_line = (
            "@@CAP g2=1 sampling=1 host_cache=0 vision=1 video=1 wide_mask=0 slot_chunk=0 lookup=0"
            + (" max_slice_nums=1" if advertise_max_slice_nums else "")
            + (" shm_ring=1" if advertise_shm_ring else "")
            + "\n"
        )
        self._out: deque[bytes] = deque([
            cap_line.encode("ascii"),
            b"@@READY arch=qwen35moe ctx=8192 kv=f16 vocab=248168 eos=151645 tp=1 slots=1 mtp=0 tok=1 vision_framing=minicpmo5\n",
        ])
        self.stderr_lines: list[str] = []
        self._seen: set[int] = set()
        self._last_visual = "I"
        self._shm_attached = False
        self._shm_name = ""
        self._shm_slots = 0
        self._shm_slot_bytes = 0
        self.fed_prompts: list[list[int]] = []
        self.all_commands: list[str] = []
        self.img_commands: list[list[str]] = []
        self.sr_commands: list[list[str]] = []
        self.sr_close_commands: list[list[str]] = []
        self.closed = False

    def _chunk_counts_for(self, w: int, h: int, effective_max_slices: int) -> list[int]:
        if self.override_chunks_for_test is not None:
            return list(self.override_chunks_for_test)
        if effective_max_slices <= 1:
            # MiniCPM-o max_slice_nums=1: best_grid returns {0, 0} -> strictly 1 overview chunk, 0 refined slices!
            return [64] if (w == h) else [63]
        if (w, h) == (448, 448):
            return [64]
        if (w, h) == (896, 672):
            n_slices = min(4, effective_max_slices)
            return [63] * (1 + n_slices)
        if (w, h) == (896, 896):
            n_slices = min(4, effective_max_slices)
            return [64] * (1 + n_slices)
        if (w, h) == (1280, 720):
            n_slices = min(6, effective_max_slices)
            return [63] * (1 + n_slices)
        if (w, h) == (1920, 1080):
            n_slices = min(8, effective_max_slices)
            return [63] * (1 + n_slices)
        n_slices = 0 if (w * h <= 512 * 512) else min(4, effective_max_slices)
        return [64] * (1 + n_slices)

    def _emit_img_reply(self, key: int, w: int, h: int, raw_len: int, wire_ms: int) -> None:
        cached = key in self._seen
        self._seen.add(key)
        eff_ms = self.max_slice_nums if self.ignore_wire_max_slices else wire_ms
        chunks = self._chunk_counts_for(w, h, eff_ms)
        rows = sum(chunks)
        n_chunks = len(chunks)
        if not cached:
            resize_us = 950.0 * n_chunks
            patch_us = 280.0 * n_chunks
            idx_us = 120.0 * n_chunks
            vit_us = 19800.0 * n_chunks
            handoff_us = 410.0 * n_chunks
            reg_us = 180.0 * n_chunks
            self.stderr_lines.extend([
                f"[B70_PROF:minicpmo_vision] pil_bicubic_resize_slice_norm bytes={raw_len} cpu_us={resize_us:.3f}",
                f"[B70_PROF:minicpmo_vision] patchify_hwc bytes={rows * 592 * 4} cpu_us={patch_us:.3f}",
                f"[B70_PROF:minicpmo_vision] index_upload bytes={rows * 16} gpu_us={idx_us:.3f}",
                f"[B70_PROF:minicpmo_vision] vit_gpu bytes={rows * 2048 * 4} gpu_us={vit_us:.3f}",
                f"[B70_PROF:minicpmo_vision] d2h_h2d_handoff bytes={rows * 2048 * 4} gpu_us={handoff_us:.3f}",
                f"[B70_PROF:minicpmo_vision] registration bytes={rows * 2048 * 4} cpu_us={reg_us:.3f}",
            ])
        sec = 0.001 if cached else round(0.022 * n_chunks, 4)
        chunks_tail = (" chunks=" + ",".join(str(c) for c in chunks)) if self.emit_chunks else ""
        self._last_visual = "I"
        self._out.append(
            f"@@IMG {key} {rows} 160000 {sec:.4f}{' cached' if cached else ''}{chunks_tail}\n".encode("ascii")
        )

    def write(self, data: bytes) -> None:
        for raw_line in data.decode("utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            self.all_commands.append(line)
            parts = line.split()
            cmd = parts[0]
            if cmd == "Q":
                self._out.append(b"@@BYE\n")
            elif cmd == "SR":
                self.sr_commands.append(parts)
                if not self.advertise_shm_ring or len(parts) != 4:
                    self._out.append(b"@@ERR bad_sr\n")
                    continue
                self._shm_name = parts[1]
                self._shm_slots = int(parts[2])
                self._shm_slot_bytes = int(parts[3])
                self._shm_attached = True
                self._out.append(
                    f"@@SHM_OK {self._shm_name} {self._shm_slots} {self._shm_slot_bytes}\n".encode("ascii")
                )
            elif cmd == "SR_CLOSE":
                self.sr_close_commands.append(parts)
                self._shm_attached = False
            elif cmd == "I":
                self.img_commands.append(parts)
                key, w, h, path = int(parts[1]), int(parts[2]), int(parts[3]), parts[4]
                wire_ms = self.max_slice_nums
                for tok in parts[5:]:
                    if tok.startswith("max_slices="):
                        wire_ms = int(tok[len("max_slices="):])
                raw = Path(path).read_bytes()
                if len(raw) != w * h * 3:
                    raise AssertionError(f"bad rgb size {len(raw)} != {w * h * 3}")
                self._emit_img_reply(key, w, h, len(raw), wire_ms)
            elif cmd == "IS":
                # Strict real SHM contract: IS <key> <slot_idx> <seq> <width> <height> <byte_len> [max_slices=N]
                if not self._shm_attached or len(parts) not in (7, 8):
                    raise AssertionError(f"Invalid IS command (expected SR attach + 7/8 fields, never file path): {parts!r}")
                self.img_commands.append(parts)
                key = int(parts[1])
                slot_idx = int(parts[2])
                seq = int(parts[3])
                w = int(parts[4])
                h = int(parts[5])
                byte_len = int(parts[6])
                if not (0 <= slot_idx < self._shm_slots) or seq < 0 or byte_len != w * h * 3 or byte_len > self._shm_slot_bytes:
                    raise AssertionError(f"Invalid IS geometry/slot: {parts!r}")
                wire_ms = self.max_slice_nums
                if len(parts) == 8:
                    if not parts[7].startswith("max_slices="):
                        raise AssertionError(f"Invalid IS trailing field: {parts!r}")
                    wire_ms = int(parts[7][len("max_slices="):])
                self._emit_img_reply(key, w, h, byte_len, wire_ms)
            elif cmd == "V":
                key, n, w, h, path = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]
                raw = Path(path).read_bytes()
                if len(raw) != n * w * h * 3:
                    raise AssertionError(f"bad video rgb size {len(raw)} != {n * w * h * 3}")
                cached = key in self._seen
                self._seen.add(key)
                rows = 64 * ((n + 1) // 2)
                sec = 0.002 if cached else 0.012 * n
                self._last_visual = "V"
                self._out.append(
                    f"@@IMG {key} {rows} 170000 {sec:.4f}{' cached' if cached else ''}\n".encode("ascii")
                )
            elif cmd in ("E", "E0"):
                hx = parts[1] if len(parts) > 1 else ""
                txt = bytes.fromhex(hx).decode("utf-8", errors="replace")
                if txt in self.SPECIAL_IDS:
                    self._out.append(f"@@IDS {self.SPECIAL_IDS[txt]}\n".encode("ascii"))
                else:
                    self._out.append(b"@@IDS 10 11 12\n")
            elif cmd == "D":
                if self._last_visual == "V":
                    out = "Frame 1 STEP-1: INIT, frame 2 STEP-2: LOAD, frame 3 STEP-3: DPAS, frame 4 STEP-4: DONE; the ball moves right."
                else:
                    out = (
                        'INV-2026-8472 $1,391.50 compute_dpas_tile(M=64, K=4304) '
                        'Qwen4-35B-A3B 473.4 Inkling-2-Mini 592.3 Qwen3.8-27B 4833.0 Qwen3.5-4B 107.4 '
                        'MINICPMO55-1080P MINICPMO55-720P RES-1280X720 CRC-720P-4A9E '
                        'HD-TILE-A1 896X896-HD HD-TILE-B2 CRC-9F14 '
                        'MINICPMO55-SD 448X448-OVERVIEW CHUNKS-64 '
                        'VIS-896-ANCHOR STAGE4A-896X672 QUAD-NW-01 QUAD-SE-04 '
                        '{"url":"https://neural.download/minicpmo55","x":1340,"y":740} '
                        'https://neural.download/arcane Deploy Model'
                    )
                self._out.append(("@@TEXT " + out.encode("utf-8").hex() + "\n").encode("ascii"))
            elif cmd == "R":
                self._out.append(b"@@OK\n")
            elif cmd == "F":
                ids = [int(x) for x in parts[1:]]
                self.fed_prompts.append(ids)
                n = len(ids)
                c0_ms = round(max(4.5, n * 0.045), 3)
                c1_ms = round(max(2.0, n * 0.015), 3)
                self.stderr_lines.append(
                    f"[B70_PROF:qwen35_prefill] thinker_prefill_chunks chunk_ms={c0_ms:.3f},{c1_ms:.3f}"
                )
                self._out.append(f"@@FED {n} 42 {c0_ms + c1_ms:.3f}\n".encode("ascii"))
            elif cmd in ("G", "G2"):
                for t in (42, 43, 44, 45):
                    self._out.append(f"@@TOK {t}\n".encode("ascii"))
                self._out.append(b"@@DONE 4 10.00\n")

    def readline_bytes(self, timeout_s: float | None = None) -> bytes:
        return self._out.popleft() if self._out else b""

    def stderr_text(self) -> str:
        return "\n".join(self.stderr_lines)

    def close(self) -> None:
        self.closed = True


class _InMemoryShmRing:
    """Zero-OS-SHM, zero-subprocess in-memory stand-in for `VisionShmRing` inside `--self-test`."""

    def __init__(self, *, slot_count: int = 3, slot_payload_bytes: int = 1920 * 1080 * 3,
                 name: str = "arcane_inmem_ring_0") -> None:
        self.name = name
        self.slot_count = slot_count
        self.slot_payload_bytes = slot_payload_bytes
        self._vshm = _load_vision_shm_ring_module()
        self._seq = 0
        self.acked_seqs: list[int] = []
        self.aborted_seqs: list[int] = []
        self.published_payloads: list[bytes] = []
        self.closed = False

    def publish(self, rgb_bytes: bytes | bytearray | memoryview, width: int, height: int, *,
                frame_key: int, max_slice_nums: int = 9, timestamp_us: int = 0) -> Any:
        raw = bytes(rgb_bytes)
        if len(raw) != width * height * 3 or len(raw) > self.slot_payload_bytes:
            raise ValueError(f"bad SHM payload size {len(raw)}")
        self._seq += 1
        slot_idx = (self._seq - 1) % self.slot_count
        self.published_payloads.append(raw)
        return self._vshm.ShmRingSlotLease(
            ring_name=self.name,
            slot_index=slot_idx,
            seq=self._seq,
            owner=self._vshm.SLOT_READY,
            pixel_format=self._vshm.PIXEL_FMT_RGB24,
            width=width,
            height=height,
            byte_len=len(raw),
            frame_key=frame_key,
            timestamp_us=timestamp_us,
            max_slice_nums=max_slice_nums,
            payload=memoryview(raw),
        )

    def host_ack_after_wire_reply(self, seq: int) -> None:
        self.acked_seqs.append(seq)

    def abort_in_flight(self, seq: int) -> None:
        self.aborted_seqs.append(seq)

    def close(self) -> None:
        self.closed = True


def _make_in_memory_http_post(
    *,
    captured_payloads: list[dict[str, Any]] | None = None,
    reject_http_400_on_lt_9: bool = False,
    expose_cache_and_slices: bool = False,
    expose_decode_ms: float | None = None,
    override_effective_chunks: list[int] | None = None,
) -> Callable[[str, dict[str, Any], float], tuple[dict[str, Any], float]]:
    """Zero-socket in-memory HTTP `/v1/chat/completions` fake for `--self-test`."""
    seen_hashes: set[str] = set()
    lock = threading.Lock()
    out_text = (
        'INV-2026-8472 $1,391.50 compute_dpas_tile(M=64, K=4304) '
        'Qwen4-35B-A3B 473.4 Inkling-2-Mini 592.3 Qwen3.8-27B 4833.0 Qwen3.5-4B 107.4 '
        '{"url":"https://neural.download/arcane","x":1340,"y":740} Deploy Model'
    )

    def _post(url: str, payload: dict[str, Any], timeout_s: float = 180.0) -> tuple[dict[str, Any], float]:
        if captured_payloads is not None:
            with lock:
                captured_payloads.append(dict(payload))
        req_ms = payload.get("max_slice_nums", MINICPMO_DEFAULT_MAX_SLICE_NUMS)
        if reject_http_400_on_lt_9 and req_ms < MINICPMO_DEFAULT_MAX_SLICE_NUMS:
            raise RuntimeError(
                'HTTP 400 from /v1/chat/completions: {"error":{"code":"unsupported_input","message":"max_slice_nums=1 required"}}'
            )
        parts = payload["messages"][0]["content"]
        img_url = next(p["image_url"]["url"] for p in parts if p.get("type") == "image_url")
        h = hashlib.sha256(f"ms={req_ms}:{img_url}".encode("utf-8")).hexdigest()
        with lock:
            is_cold = h not in seen_hashes
            seen_hashes.add(h)
        elapsed_ms = 18.5 if is_cold else 2.2
        resp: dict[str, Any] = {
            "choices": [{"message": {"content": out_text}}],
            "usage": {"prompt_tokens": 128, "completion_tokens": 24, "total_tokens": 152},
        }
        if expose_cache_and_slices:
            resp["cached"] = not is_cold
            if override_effective_chunks is not None:
                resp["effective_chunks"] = list(override_effective_chunks)
            elif int(req_ms) == 1:
                resp["effective_chunks"] = [63]
            else:
                resp["effective_chunks"] = [63] * (1 + min(4, int(req_ms)))
        if expose_decode_ms is not None:
            resp["decode_ms"] = expose_decode_ms
        return resp, elapsed_ms

    return _post


def run_self_test(workdir: Path | None = None) -> int:
    """Strictly offline / inert CPU self-test: ZERO GPU, ZERO subprocess, ZERO sockets, ZERO journalctl, ZERO models."""
    checks = 0

    def _check(cond: bool, msg: str) -> None:
        nonlocal checks
        if not cond:
            raise AssertionError(f"SELF_TEST_FAIL: {msg}")
        checks += 1

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("self-test must stay strictly offline/inert (subprocess/socket forbidden)")

    with (
        mock.patch.object(subprocess, "Popen", side_effect=_forbid),
        mock.patch.object(subprocess, "run", side_effect=_forbid),
        mock.patch.object(socket, "socket", side_effect=_forbid),
    ):
        # 0. Prove inertness guards are armed
        for fn in (subprocess.Popen, subprocess.run, socket.socket):
            threw = False
            try:
                fn()
            except AssertionError:
                threw = True
            _check(threw, f"inertness guard failed to trap {fn}")

        # 1. Preset & CLI validation checks
        _check("minicpm-o-5.5" in MODEL_PRESETS, "minicpm-o-5.5 preset missing")
        mc = MODEL_PRESETS["minicpm-o-5.5"]
        _check(mc["arch"] == "qwen35moe", f"bad minicpm-o-5.5 arch: {mc['arch']}")
        _check(mc["vision_framing"] == "minicpmo5", f"bad vision_framing: {mc.get('vision_framing')}")
        _check(mc["kv"] == "f16" and mc["mode"] == "balanced", "bad minicpm-o-5.5 kv/mode")
        _check(mc["max_slice_nums"] == 9 and mc["ctx"] == 8192, "bad minicpm-o-5.5 max_slice_nums/ctx")
        mc_cmd = build_engine_serve_cmd(
            DEFAULT_ENGINE_BIN, mc["model"], mc["vision"],
            cards=mc["cards"], ctx=mc["ctx"], mode=mc["mode"], kv=mc["kv"],
        )
        _check("--kv" in mc_cmd and "f16" in mc_cmd and "--mode" in mc_cmd and "balanced" in mc_cmd,
               f"missing --kv/--mode in serve cmd: {mc_cmd}")

        # --max-slice-nums CLI bounds
        _check(parse_args([]).max_slice_nums == 9, "default --max-slice-nums must be 9")
        _check(parse_args(["--max-slice-nums", "4"]).max_slice_nums == 4, "explicit --max-slice-nums 4 failed")
        for bad_val in ("0", "10", "-1"):
            rejected = False
            try:
                _parse_max_slice_nums(bad_val)
            except argparse.ArgumentTypeError:
                rejected = True
            _check(rejected, f"--max-slice-nums={bad_val} must be rejected")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 2. All 5 MiniCPM-o 5.5 resolutions + 3 legacy cases (PIL + pure-Python P6 PPM fallback)
            mc_cases = generate_test_suite(workdir=tmp_dir, cases=MINICPMO_RESOLUTION_CASES)
            legacy_cases = generate_test_suite(workdir=tmp_dir, cases=LEGACY_RESOLUTION_CASES)
            all_cases = mc_cases + legacy_cases
            _check(len(mc_cases) == 5 and len(legacy_cases) == 3, "expected 5 MiniCPM-o + 3 legacy cases")
            expected_dims = {
                "minicpmo_1080p": (1920, 1080),
                "minicpmo_720p": (1280, 720),
                "minicpmo_896x896": (896, 896),
                "minicpmo_448x448": (448, 448),
                "vis_896": (896, 672),
                "ocr_512": (512, 512),
                "table_1024": (1024, 1024),
                "browser_1080p": (1920, 1080),
            }
            for c in all_cases:
                _check((c.width, c.height) == expected_dims[c.case_id], f"wrong dims for {c.case_id}")
                _check(c.rgb_path.stat().st_size == c.width * c.height * 3, f"wrong rgb size for {c.case_id}")
                _check(c.image_path.exists(), f"missing image file for {c.case_id}")
                _, _, builder = _CASE_SPECS[c.case_id]
                rgb_pure, ppm_pure = _render_case_pure(c.case_id, c.width, c.height, builder())
                _check(len(rgb_pure) == c.width * c.height * 3, f"bad pure RGB size for {c.case_id}")
                _check(ppm_pure.startswith(f"P6\n{c.width} {c.height}\n255\n".encode("ascii")),
                       f"bad PPM header for {c.case_id}")

            # 3. Scoring helpers
            ocr_s = score_ocr("Invoice INV-2026-8472 total $1,391.50 fn compute_dpas_tile(M=64, K=4304)",
                              legacy_cases[0].expected_tokens)
            _check(ocr_s["ocr_recall"] == 1.0 and ocr_s["exact_match"], f"ocr score failed: {ocr_s}")
            tbl_s = score_table_qa(
                "Qwen4-35B-A3B 473.4 Inkling-2-Mini 592.3 Qwen3.8-27B 4833.0 Qwen3.5-4B 107.4",
                legacy_cases[1].expected_tokens, table_cells=legacy_cases[1].table_cells,
            )
            _check(tbl_s["table_qa_accuracy"] == 1.0, f"table score failed: {tbl_s}")
            ui_s = score_ui_grounding('{"x": 1344, "y": 738}', legacy_cases[2].buttons[0].bbox_px)
            _check(ui_s["hit"] and ui_s["dist_px"] < 15.0, f"ui grounding failed: {ui_s}")
            vid_s = score_video_temporal("STEP-1: INIT STEP-2: LOAD STEP-3: DPAS STEP-4: DONE", VIDEO_STEP_LABELS)
            _check(vid_s["temporal_recall"] == 1.0 and vid_s["temporal_order_ok"], f"video score failed: {vid_s}")

            # 4. In-memory fake MiniCPM-o 5.5 pipe (ZERO subprocesses!)
            transports: list[_InMemoryMiniCpmOPipeTransport] = []

            def _factory(cmd: list[str], *, env: Any = None, timeout_s: float = 180.0,
                         vision_framing: str = "") -> EnginePipeClient:
                tr = _InMemoryMiniCpmOPipeTransport(max_slice_nums=9)
                transports.append(tr)
                return EnginePipeClient(cmd, env=env, timeout_s=timeout_s,
                                        vision_framing=vision_framing or "minicpmo5", transport=tr)

            pipe_res = run_pipe_suite(
                ["in-memory-minicpmo5"], "MiniCPM-o 5.5 (In-Memory)", mc_cases,
                workdir=tmp_dir, seq_burst=1, video_frames=4, video_size=128,
                vision_framing="minicpmo5", max_slice_nums=9, client_factory=_factory,
            )
            _check(len(pipe_res["runs"]) == 5, f"expected 5 MiniCPM-o runs, got {len(pipe_res['runs'])}")
            _check(transports and transports[0].closed, "in-memory transport must close cleanly via Q -> @@BYE")

            runs_by_id = {r["resolution_id"]: r for r in pipe_res["runs"]}
            # Verify chunks= parsing on 448x448 and 896x672
            _check(runs_by_id["minicpmo_448x448"]["chunk_counts"] == [64],
                   f"448x448 chunks mismatch: {runs_by_id['minicpmo_448x448']['chunk_counts']}")
            _check(runs_by_id["vis_896"]["chunk_counts"] == [63, 63, 63, 63, 63],
                   f"vis_896 chunks mismatch: {runs_by_id['vis_896']['chunk_counts']}")

            # Verify <image>/<slice> framing in actual fed prompts (case index 3 = 448x448 -> prompt 6, index 4 = vis_896 -> prompt 8)
            tr0 = transports[0]
            p_448 = tr0.fed_prompts[6]
            p_896 = tr0.fed_prompts[8]
            _check(p_448.count(248001) == 1 and p_448.count(248002) == 1 and 248003 not in p_448,
                   "448x448 must have 1 <image>...</image> and 0 <slice> blocks")
            _check(p_896.count(248001) == 1 and p_896.count(248002) == 1
                   and p_896.count(248003) == 4 and p_896.count(248004) == 4,
                   "vis_896 must have 1 <image>...</image> and 4 <slice>...</slice> blocks")

            # Verify all E2E stage timers populated and reconciled on every MiniCPM-o legacy-file run
            for r in pipe_res["runs"]:
                st = r["stage_timers"]
                for k in STAGE_TIMER_KEYS:
                    if k == "shm_publish_ms":
                        _check(st[k] is None, f"legacy_file run must keep shm_publish_ms=None on {r['resolution_id']}: {st[k]}")
                    else:
                        _check(isinstance(st[k], (int, float)) and st[k] >= 0.0,
                               f"stage timer {k} missing/invalid on {r['resolution_id']}: {st[k]}")
                _check(st["ipc_tempfile_ms"] is not None and st["ipc_tempfile_ms"] >= 0.0 and st["shm_publish_ms"] is None,
                       f"legacy_file must populate ipc_tempfile_ms and leave shm_publish_ms=None: {st}")
                _check(isinstance(st["thinker_prefill_chunk_list_ms"], list)
                       and len(st["thinker_prefill_chunk_list_ms"]) == 2,
                       f"missing per-chunk prefill list on {r['resolution_id']}")
                _check(st["arrival_to_done_ms"] >= st["arrival_to_first_token_ms"] >= st["arrival_to_fed_ms"] > 0.0,
                       f"wall reconciliation failed on {r['resolution_id']}: {st}")
                _check(r["encode_warm_cached"] is True, f"warm cache probe failed on {r['resolution_id']}")
                _check(r["frame_scope"] == "fresh_full_detail" and r["cached"] is False,
                       f"unexpected scope on {r['resolution_id']}")
                _check(r["requested_max_slice_nums"] == 9 and r["effective_chunks"] == r["chunk_counts"]
                       and r["effective_slice_count"] == max(0, len(r["chunk_counts"]) - 1),
                       f"effective slice metadata mismatch on {r['resolution_id']}")
                _check(r["vit_gpu_fps"] is not None and r["vit_gpu_fps_denom"] == "vit_gpu_ms",
                       f"bad vit_gpu_fps on {r['resolution_id']}")
                _check(r["image_encode_fps"] is not None and r["image_encode_fps_denom"] == "encode_cold_ms",
                       f"bad image_encode_fps on {r['resolution_id']}")
                _check(r["raw_frame_e2e_fps"] is not None and r["raw_frame_e2e_fps_denom"] == "arrival_to_fed_ms",
                       f"bad raw_frame_e2e_fps on {r['resolution_id']}")
                _check(r["ttft_fps"] is not None and r["ttft_fps_denom"] == "arrival_to_first_token_ms",
                       f"bad ttft_fps on {r['resolution_id']}")
                _check(r["committed_turn_fps"] is not None and r["committed_turn_fps_denom"] == "arrival_to_done_ms",
                       f"bad committed_turn_fps on {r['resolution_id']}")
                _check(r["pure_decode_tok_s"] is not None and r["e2e_wall_output_tok_s"] is not None,
                       f"missing output tok/s split on {r['resolution_id']}")

            # 4b. Issue #795: exact pipe command capture for max_slice_nums in {1, 4, 9} across cold/warm/burst/adaptive
            vis896_case = [c for c in mc_cases if c.case_id == "vis_896"]
            pipe_keys_by_ms: dict[int, int] = {}
            for ms_val, is_adapt, expected_scope in ((1, False, "reduced_slice"), (4, False, "reduced_slice"), (9, False, "fresh_full_detail"), (4, True, "adaptive")):
                cap_tr: list[_InMemoryMiniCpmOPipeTransport] = []

                def _ms_factory(cmd: list[str], *, env: Any = None, timeout_s: float = 180.0,
                                vision_framing: str = "") -> EnginePipeClient:
                    tr = _InMemoryMiniCpmOPipeTransport(max_slice_nums=9, advertise_max_slice_nums=True)
                    cap_tr.append(tr)
                    return EnginePipeClient(cmd, env=env, timeout_s=timeout_s,
                                            vision_framing="minicpmo5", transport=tr)

                ms_res = run_pipe_suite(
                    ["in-memory-minicpmo5"], f"MiniCPM-o ms={ms_val}", vis896_case,
                    workdir=tmp_dir, seq_burst=2, vision_framing="minicpmo5",
                    max_slice_nums=ms_val, adaptive=is_adapt, client_factory=_ms_factory,
                )
                tr_ms = cap_tr[0]
                run0 = ms_res["runs"][0]
                _check(len(tr_ms.img_commands) == 4, f"expected 4 I cmds (cold+warm+2 burst), got {len(tr_ms.img_commands)}")
                # Ordinary pipe MUST emit ONLY `I` (never fake file-path `IS`)
                _check(all(c[0] == "I" for c in tr_ms.img_commands), f"ordinary pipe must emit only I: {tr_ms.img_commands}")
                if ms_val == 9:
                    _check(all(len(c) == 5 for c in tr_ms.img_commands),
                           f"max_slice_nums=9 must emit legacy 5-field I cmds: {tr_ms.img_commands}")
                else:
                    _check(all(len(c) == 6 and c[5] == f"max_slices={ms_val}" for c in tr_ms.img_commands),
                           f"max_slice_nums={ms_val} must emit max_slices={ms_val} on cold/warm/burst: {tr_ms.img_commands}")
                _check(run0["requested_max_slice_nums"] == ms_val, f"bad requested_max_slice_nums: {run0}")
                expected_eff_slices = 0 if ms_val == 1 else min(4, ms_val)
                _check(run0["effective_slice_count"] == expected_eff_slices
                       and run0["effective_chunks"] == [63] * (1 + expected_eff_slices),
                       f"bad effective slices/chunks for vis_896 ms={ms_val}: {run0['effective_slice_count']} / {run0['effective_chunks']}")
                _check(run0["frame_scope"] == expected_scope, f"bad scope for ms={ms_val} adapt={is_adapt}: {run0['frame_scope']}")
                if not is_adapt:
                    pipe_keys_by_ms[ms_val] = int(tr_ms.img_commands[0][1])
            _check(len(set(pipe_keys_by_ms.values())) == 3,
                   f"cache keys for max_slice_nums in {{1,4,9}} must be distinct: {pipe_keys_by_ms}")

            # 4b-bis. Wave CS/CV: verify real SHM `SR` -> `@@SHM_OK` + `IS <key> <slot> <seq> <w> <h> <bytes> [max_slices=N]` + `SR_CLOSE`
            _check(parse_args([]).shm is False, "default --shm must be False")
            _check(parse_args(["--shm"]).shm is True, "--shm flag failed to parse")
            _check(pipe_res["transport"] == "legacy_file" and all(r["transport"] == "legacy_file" for r in pipe_res["runs"]),
                   "default pipe suite must record transport='legacy_file'")

            # --shm on worker WITHOUT @@CAP shm_ring=1 -> fail closed BEFORE creating SHM or sending SR/IS!
            noshm_trs: list[_InMemoryMiniCpmOPipeTransport] = []
            noshm_rings_created: list[Any] = []

            def _noshm_factory(cmd: list[str], *, env: Any = None, timeout_s: float = 180.0,
                               vision_framing: str = "") -> EnginePipeClient:
                tr = _InMemoryMiniCpmOPipeTransport(advertise_max_slice_nums=True, advertise_shm_ring=False)
                noshm_trs.append(tr)
                return EnginePipeClient(cmd, env=env, timeout_s=timeout_s,
                                        vision_framing="minicpmo5", transport=tr)

            def _record_ring_factory(**kw: Any) -> _InMemoryShmRing:
                r = _InMemoryShmRing(**kw)
                noshm_rings_created.append(r)
                return r

            noshm_failed = False
            try:
                run_pipe_suite(
                    ["in-memory-noshm"], "NoShm-Worker", vis896_case,
                    workdir=tmp_dir, seq_burst=1, vision_framing="minicpmo5",
                    max_slice_nums=9, use_shm=True, shm_ring_factory=_record_ring_factory,
                    client_factory=_noshm_factory,
                )
            except RuntimeError as exc:
                noshm_failed = "shm_ring=1" in str(exc)
            _check(noshm_failed, "--shm on worker lacking shm_ring=1 must fail closed")
            _check(len(noshm_rings_created) == 0, "must allocate 0 SHM rings when worker lacks shm_ring=1")
            _check(len(noshm_trs[0].sr_commands) == 0 and len(noshm_trs[0].img_commands) == 0,
                   "must send 0 SR/IS commands when worker lacks shm_ring=1")

            # --shm full wire grammar capture across max_slice_nums in {1, 4, 9} with ZERO tempfiles created!
            for shm_ms in (1, 4, 9):
                shm_trs: list[_InMemoryMiniCpmOPipeTransport] = []
                shm_rings: list[_InMemoryShmRing] = []

                def _shm_factory(cmd: list[str], *, env: Any = None, timeout_s: float = 180.0,
                                 vision_framing: str = "") -> EnginePipeClient:
                    tr = _InMemoryMiniCpmOPipeTransport(
                        max_slice_nums=9, advertise_max_slice_nums=True, advertise_shm_ring=True
                    )
                    shm_trs.append(tr)
                    return EnginePipeClient(cmd, env=env, timeout_s=timeout_s,
                                            vision_framing="minicpmo5", transport=tr)

                def _mk_inmem_ring(**kw: Any) -> _InMemoryShmRing:
                    r = _InMemoryShmRing(**kw)
                    shm_rings.append(r)
                    return r

                with mock.patch.object(tempfile, "mkstemp", side_effect=AssertionError("0 tempfiles allowed in --shm mode")):
                    shm_res = run_pipe_suite(
                        ["in-memory-shm"], f"MiniCPM-o SHM ms={shm_ms}", vis896_case,
                        workdir=tmp_dir, seq_burst=2, vision_framing="minicpmo5",
                        max_slice_nums=shm_ms, use_shm=True, shm_slot_count=3,
                        shm_ring_factory=_mk_inmem_ring, client_factory=_shm_factory,
                    )
                tr_s = shm_trs[0]
                rg_s = shm_rings[0]
                _check(shm_res["transport"] == "shm" and shm_res["runs"][0]["transport"] == "shm",
                       f"--shm must record transport='shm' (ms={shm_ms})")
                shm_st = shm_res["runs"][0]["stage_timers"]
                _check(isinstance(shm_st["shm_publish_ms"], (int, float)) and shm_st["shm_publish_ms"] >= 0.0
                       and shm_st["ipc_tempfile_ms"] is None,
                       f"--shm run must populate shm_publish_ms and leave ipc_tempfile_ms=None (ms={shm_ms}): {shm_st}")
                exp_shm_slices = 0 if shm_ms == 1 else min(4, shm_ms)
                _check(shm_res["runs"][0]["effective_chunks"] == [63] * (1 + exp_shm_slices)
                       and shm_res["runs"][0]["effective_slice_count"] == exp_shm_slices,
                       f"--shm vis_896 cap={shm_ms} chunks mismatch: {shm_res['runs'][0]['effective_chunks']}")
                _check(len(tr_s.sr_commands) == 1 and tr_s.sr_commands[0][0] == "SR" and tr_s.sr_commands[0][1] == rg_s.name,
                       f"expected 1 SR attach command: {tr_s.sr_commands}")
                # 1 cold + 1 warm + 2 seq_burst = 4 IS commands (and ZERO I commands!)
                _check(len(tr_s.img_commands) == 4 and all(c[0] == "IS" for c in tr_s.img_commands),
                       f"expected 4 IS commands (0 I): {tr_s.img_commands}")
                byte_str = str(vis896_case[0].width * vis896_case[0].height * 3)
                for seq_i, icmd in enumerate(tr_s.img_commands, start=1):
                    _check(icmd[2] == str((seq_i - 1) % 3) and icmd[3] == str(seq_i)
                           and icmd[4] == "896" and icmd[5] == "672" and icmd[6] == byte_str,
                           f"IS wire grammar mismatch at seq {seq_i}: {icmd}")
                    if shm_ms == 9:
                        _check(len(icmd) == 7, f"IS at ms=9 must have 7 fields: {icmd}")
                    else:
                        _check(len(icmd) == 8 and icmd[7] == f"max_slices={shm_ms}",
                               f"IS at ms={shm_ms} must have trailing max_slices={shm_ms}: {icmd}")
                _check(rg_s.acked_seqs == [1, 2, 3, 4], f"expected monotonic host ACKs [1,2,3,4], got {rg_s.acked_seqs}")
                _check(len(tr_s.sr_close_commands) == 1 and tr_s.sr_close_commands[0] == ["SR_CLOSE", rg_s.name],
                       f"expected clean SR_CLOSE teardown: {tr_s.sr_close_commands}")
                _check(rg_s.closed is True, "SHM ring must be closed on teardown")

            tr_shm = _InMemoryMiniCpmOPipeTransport(advertise_max_slice_nums=True, advertise_shm_ring=True)
            cli_shm = EnginePipeClient(["in-memory-shm"], vision_framing="minicpmo5", transport=tr_shm)
            try:
                unattached_failed = False
                try:
                    cli_shm.register_shm_image(7, 0, 1, 896, 672, 896 * 672 * 3, max_slice_nums=2)
                except RuntimeError:
                    unattached_failed = True
                _check(unattached_failed and len(tr_shm.img_commands) == 0,
                       "IS before SR -> @@SHM_OK attach must fail closed with 0 commands")
                cli_shm.attach_shm_ring("arcane-test-ring", 4, 896 * 672 * 3)
                shm_reg = cli_shm.register_shm_image(7, 0, 1, 896, 672, 896 * 672 * 3, max_slice_nums=2)
                _check(tr_shm.img_commands[0] == ["IS", "7", "0", "1", "896", "672", str(896 * 672 * 3), "max_slices=2"],
                       f"unexpected real SHM IS command: {tr_shm.img_commands[0]}")
                _check(shm_reg["effective_slice_count"] == 2 and shm_reg["effective_chunks"] == [63, 63, 63],
                       f"unexpected SHM reply metadata: {shm_reg}")
            finally:
                cli_shm.close()

            # 4b-ter. Wave CS/CX: contradictory @@IMG replies MUST fail closed across BOTH legacy I and SHM IS!
            # Including cap=1 returning 2 chunks ([63, 63] -> 1 refined slice > 0 allowed for cap=1 overview-only)!
            for bad_chunks_case, ignore_wire, label in (
                (None, True, "cap=1 returning 5 chunks"),
                ([63, 63], False, "cap=1 returning 2 chunks (must be overview-only 1 chunk)"),
            ):
                # Legacy I pipe rejection
                tr_contra = _InMemoryMiniCpmOPipeTransport(
                    max_slice_nums=9, advertise_max_slice_nums=True,
                    ignore_wire_max_slices=ignore_wire, override_chunks_for_test=bad_chunks_case,
                )
                cli_contra = EnginePipeClient(["in-memory-contra"], vision_framing="minicpmo5", transport=tr_contra)
                try:
                    contra_failed = False
                    try:
                        cli_contra.register_image(88, vis896_case[0].width, vis896_case[0].height, vis896_case[0].rgb_path,
                                                  max_slice_nums=1)
                    except RuntimeError as exc:
                        contra_failed = "Contradictory @@IMG reply" in str(exc)
                    _check(contra_failed, f"legacy I {label} must fail closed")
                finally:
                    cli_contra.close()

                # SHM IS pipe rejection (both register_shm_rgb and register_shm_image)
                tr_shm_contra = _InMemoryMiniCpmOPipeTransport(
                    max_slice_nums=9, advertise_max_slice_nums=True, advertise_shm_ring=True,
                    ignore_wire_max_slices=ignore_wire, override_chunks_for_test=bad_chunks_case,
                )
                cli_shm_contra = EnginePipeClient(["in-memory-shm-contra"], vision_framing="minicpmo5", transport=tr_shm_contra)
                ring_contra: list[_InMemoryShmRing] = []
                try:
                    def _mk_contra_ring(**kw: Any) -> _InMemoryShmRing:
                        r = _InMemoryShmRing(**kw)
                        ring_contra.append(r)
                        return r
                    cli_shm_contra.open_shm_ring(
                        slot_payload_bytes=vis896_case[0].width * vis896_case[0].height * 3,
                        slot_count=2, ring_factory=_mk_contra_ring,
                    )
                    shm_contra_failed = False
                    try:
                        cli_shm_contra.register_shm_rgb(
                            89, vis896_case[0].width, vis896_case[0].height,
                            vis896_case[0].rgb_path.read_bytes(), max_slice_nums=1,
                        )
                    except RuntimeError as exc:
                        shm_contra_failed = "Contradictory @@IMG reply" in str(exc)
                    _check(shm_contra_failed and ring_contra[0].aborted_seqs == [1],
                           f"SHM IS register_shm_rgb {label} must fail closed and abort slot")
                finally:
                    cli_shm_contra.close()

            # 4b-quater. Wave CS/CX: cap=1 returning 2 chunks ([64, 64]) or 5 chunks, or cap<9 missing slice evidence -> MUST classify as 'unqualified'
            _check(
                classify_frame_scope(cached=False, max_slice_nums=1, effective_chunks=[64], effective_slice_count=0) == "reduced_slice",
                "cap=1 with strictly 1 overview chunk ([64]) must classify as reduced_slice",
            )
            _check(
                classify_frame_scope(cached=False, max_slice_nums=1, effective_chunks=[64, 64], effective_slice_count=1) == "unqualified",
                "cap=1 with 2 chunks ([64, 64]) must classify as unqualified, NEVER reduced_slice",
            )
            _check(
                classify_frame_scope(cached=False, max_slice_nums=1, effective_chunks=[63, 63, 63, 63, 63], effective_slice_count=4) == "unqualified",
                "cap=1 with 5 chunks (4 refined slices) must classify as unqualified, never reduced_slice",
            )
            _check(
                classify_frame_scope(cached=False, max_slice_nums=4, effective_chunks=None, effective_slice_count=None) == "unqualified",
                "cap=4 with missing effective slice evidence must classify as unqualified, never reduced_slice",
            )
            # HTTP path with cap=1 returning 2 chunks [64, 64] -> unqualified + rejected by validate_no_scope_mixing
            http_cap1_bad = run_http_suite(
                "http://in-memory.invalid:8000", "Mock-HTTP-Cap1-2Chunks", legacy_cases[:1],
                concurrency=1, helper_probe=False, workdir=tmp_dir, max_slice_nums=1,
                http_post_fn=_make_in_memory_http_post(expose_cache_and_slices=True, override_effective_chunks=[64, 64]),
            )
            _check(http_cap1_bad["runs"][0]["frame_scope"] == "unqualified",
                   f"HTTP cap=1 with [64, 64] must be unqualified: {http_cap1_bad['runs'][0]}")
            for bad_reduced in (
                {"resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 1, "max_slice_nums": 1,
                 "adaptive": False, "effective_chunks": [64, 64], "effective_slice_count": 1, "frame_scope": "reduced_slice"},
                http_cap1_bad["runs"][0],
                {"resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 1, "max_slice_nums": 1,
                 "adaptive": False, "effective_chunks": [63, 63, 63, 63, 63], "effective_slice_count": 4, "frame_scope": "reduced_slice"},
                {"resolution_id": "vis_896", "cached": False, "requested_max_slice_nums": 4, "max_slice_nums": 4,
                 "adaptive": False, "effective_chunks": None, "effective_slice_count": None, "frame_scope": "reduced_slice"},
            ):
                for req_sc in ("reduced_slice", "fresh_full_detail"):
                    threw_sc = False
                    try:
                        validate_no_scope_mixing([bad_reduced], required_scope=req_sc)
                    except ValueError:
                        threw_sc = True
                    _check(threw_sc, f"validate_no_scope_mixing must reject {bad_reduced} for {req_sc}")

            # 4c. Issue #795: unsupported @@CAP (no max_slice_nums=1) with max_slice_nums < 9 -> fail closed with 0 commands sent!
            incap_tr: list[_InMemoryMiniCpmOPipeTransport] = []

            def _incap_factory(cmd: list[str], *, env: Any = None, timeout_s: float = 180.0,
                               vision_framing: str = "") -> EnginePipeClient:
                tr = _InMemoryMiniCpmOPipeTransport(advertise_max_slice_nums=False)
                incap_tr.append(tr)
                return EnginePipeClient(cmd, env=env, timeout_s=timeout_s,
                                        vision_framing="minicpmo5", transport=tr)

            incap_failed = False
            try:
                run_pipe_suite(
                    ["in-memory-incap"], "Incapable-Worker", vis896_case,
                    workdir=tmp_dir, seq_burst=1, vision_framing="minicpmo5",
                    max_slice_nums=4, client_factory=_incap_factory,
                )
            except RuntimeError:
                incap_failed = True
            _check(incap_failed, "incapable worker must fail closed when max_slice_nums < 9")
            _check(len(incap_tr[0].img_commands) == 0,
                   f"incapable worker must receive 0 I/IS commands, got {incap_tr[0].img_commands}")
            _check(all(cmd == "Q" for cmd in incap_tr[0].all_commands),
                   f"incapable worker must receive 0 non-Q commands, got {incap_tr[0].all_commands}")

            # Native V video check
            video_run = pipe_res["video_runs"][0]
            _check(video_run["n_frames"] == 4 and video_run["vision_row_reduction"] == 2.0, f"bad video_run: {video_run}")
            _check(video_run["temporal_recall"] == 1.0 and video_run["temporal_order_ok"], f"bad video recall: {video_run}")

            # 5. parse_b70_prof() unit checks (MiniCPM-o stages + legacy image_d2h + None for absent stages)
            prof_sample = "\n".join([
                "[B70_PROF:minicpmo_vision] pil_bicubic_resize_slice_norm bytes=1024 cpu_us=4200.000",
                "[B70_PROF:minicpmo_vision] patchify_hwc bytes=2048 cpu_us=1100.000",
                "[B70_PROF:minicpmo_vision] index_upload bytes=256 gpu_us=300.000",
                "[B70_PROF:minicpmo_vision] vit_gpu bytes=4096 gpu_us=19800.000",
                "[B70_PROF:minicpmo_vision] d2h_h2d_handoff bytes=4096 gpu_us=1400.000",
                "[B70_PROF:minicpmo_vision] registration bytes=4096 cpu_us=500.000",
                "[B70_PROF:qwen35_prefill] thinker_prefill_chunks chunk_ms=18.5,6.2",
                "[B70_PROF:qwen35_vision] image_d2h bytes=1048576 gpu_us=1250.000",
            ])
            parsed_p = parse_b70_prof(prof_sample)
            pst = parsed_p["stage_timers"]
            _check(parsed_p["enabled"] is True, "parse_b70_prof enabled must be True")
            _check(parsed_p["image_d2h_ms"] == 1.25, f"legacy image_d2h_ms mismatch: {parsed_p['image_d2h_ms']}")
            _check(pst["pil_bicubic_resize_slice_norm_ms"] == 4.2, f"resize_slice_norm mismatch: {pst}")
            _check(pst["patchify_hwc_ms"] == 1.1, f"patchify_hwc mismatch: {pst}")
            _check(pst["index_upload_ms"] == 0.3, f"index_upload mismatch: {pst}")
            _check(pst["vit_gpu_ms"] == 19.8, f"vit_gpu mismatch: {pst}")
            _check(pst["d2h_h2d_handoff_ms"] == 2.65, f"d2h_h2d_handoff mismatch: {pst}")
            _check(pst["registration_ms"] == 0.5, f"registration mismatch: {pst}")
            _check(pst["thinker_prefill_chunks_ms"] == 24.7 and pst["thinker_prefill_chunk_list_ms"] == [18.5, 6.2],
                   f"thinker_prefill_chunks mismatch: {pst}")
            _check(pst["decode_ms"] is None and pst["ipc_tempfile_ms"] is None and pst["shm_publish_ms"] is None,
                   "unobserved stages must stay None (never fabricated)")

            # 6. Issue #790/#795 scope contamination + tri-state cached + 4-way FPS separation checks
            fps_both = compute_scope_fps(
                {"vit_gpu_ms": 20.0, "arrival_to_fed_ms": 100.0, "arrival_to_first_token_ms": 200.0, "arrival_to_done_ms": 1000.0},
                encode_cold_ms=25.0,
            )
            _check(fps_both["vit_gpu_fps"] == 50.0 and fps_both["image_encode_fps"] == 40.0, f"bad vit/encode fps: {fps_both}")
            _check(fps_both["raw_frame_e2e_fps"] == 10.0, f"bad raw_frame_e2e_fps: {fps_both}")
            _check(fps_both["ttft_fps"] == 5.0 and fps_both["committed_turn_fps"] == 1.0,
                   f"200ms TTFT vs 1000ms committed turn must yield ttft_fps=5.0, committed_turn_fps=1.0: {fps_both}")
            fps_ttft_only = compute_scope_fps({"arrival_to_first_token_ms": 200.0}, encode_cold_ms=25.0)
            _check(fps_ttft_only["ttft_fps"] == 5.0 and fps_ttft_only["committed_turn_fps"] is None,
                   f"committed_turn_fps must be None when only TTFT exists: {fps_ttft_only}")
            _check(fps_ttft_only["vit_gpu_fps"] is None and fps_ttft_only["image_encode_fps"] == 40.0,
                   f"vit_gpu_fps must never relabel image_encode_fps: {fps_ttft_only}")
            fps_null = compute_scope_fps({})
            _check(all(fps_null[k] is None for k in ("vit_gpu_fps", "image_encode_fps", "raw_frame_e2e_fps", "ttft_fps", "committed_turn_fps")),
                   f"null timers must produce None across all 5 FPS fields: {fps_null}")

            validate_no_scope_mixing(pipe_res["runs"], required_scope="fresh_full_detail")
            _check(True, "fresh_full_detail runs passed validate_no_scope_mixing")
            base_fresh = dict(pipe_res["runs"][0])
            for bad_label, overrides in (
                ("cached", {"cached": True, "frame_scope": "cached"}),
                ("unknown_cached_none", {"cached": None, "frame_scope": "unqualified"}),
                ("unknown_cached_claiming_fresh", {"cached": None, "frame_scope": "fresh_full_detail"}),
                ("missing_slice_evidence_claiming_fresh", {"effective_chunks": None, "effective_slice_count": None, "frame_scope": "fresh_full_detail"}),
                ("reduced_slice", {"requested_max_slice_nums": 4, "max_slice_nums": 4, "effective_chunks": [63, 63, 63, 63, 63], "effective_slice_count": 4, "frame_scope": "reduced_slice"}),
                ("adaptive", {"adaptive": True, "frame_scope": "adaptive"}),
                ("mislabeled_cached", {"cached": True, "frame_scope": "fresh_full_detail"}),
                ("mislabeled_reduced", {"requested_max_slice_nums": 4, "max_slice_nums": 4, "effective_chunks": [63, 63, 63, 63, 63], "effective_slice_count": 4, "frame_scope": "fresh_full_detail"}),
            ):
                bad_run = {**base_fresh, **overrides}
                raised = False
                try:
                    validate_no_scope_mixing([base_fresh, bad_run], required_scope="fresh_full_detail")
                except ValueError:
                    raised = True
                _check(raised, f"validate_no_scope_mixing MUST raise ValueError on {bad_label}")

            mixed_runs = [
                base_fresh,
                {**base_fresh, "cached": True, "frame_scope": "cached"},
                {**base_fresh, "requested_max_slice_nums": 4, "max_slice_nums": 4, "effective_chunks": [63, 63, 63, 63, 63], "effective_slice_count": 4, "frame_scope": "reduced_slice"},
                {**base_fresh, "adaptive": True, "frame_scope": "adaptive"},
                {**base_fresh, "cached": None, "frame_scope": "unqualified"},
            ]
            mixed_summary = summarize_scope_metrics(mixed_runs, require_fresh_full_detail=False)
            _check(mixed_summary["contaminated"] is True and mixed_summary["unqualified_count"] == 1,
                   f"mixed summary must flag contaminated=True and unqualified_count=1: {mixed_summary}")
            _check(mixed_summary["buckets"]["fresh_full_detail"]["run_count"] == 1
                   and mixed_summary["buckets"]["cached"]["run_count"] == 1
                   and mixed_summary["buckets"]["reduced_slice"]["run_count"] == 1
                   and mixed_summary["buckets"]["adaptive"]["run_count"] == 1
                   and mixed_summary["buckets"]["unqualified"]["run_count"] == 1,
                   f"buckets did not partition cleanly: {mixed_summary}")
            strict_raised = False
            try:
                summarize_scope_metrics(mixed_runs, require_fresh_full_detail=True)
            except ValueError:
                strict_raised = True
            _check(strict_raised, "summarize_scope_metrics(require_fresh_full_detail=True) must raise ValueError on mixed runs")

            # 7. In-memory fake HTTP transport (ZERO sockets!) — tri-state cached, max_slice_nums payload capture, HTTP 400 fail-closed
            http_res = run_http_suite(
                "http://in-memory.invalid:8000", "Mock-HTTP-Helper", legacy_cases,
                concurrency=2, helper_probe=True, workdir=tmp_dir,
                http_post_fn=_make_in_memory_http_post(),
            )
            _check(len(http_res["runs"]) == 3, f"expected 3 HTTP runs, got {len(http_res['runs'])}")
            _check(all(r["helper_cache_speedup"] is not None and r["helper_cache_speedup"] > 2.0 for r in http_res["runs"]),
                   "HTTP helper cache speedup failed")
            _check(all(r["cached"] is None and r["frame_scope"] == "unqualified" for r in http_res["runs"]),
                   "HTTP response lacking cache status MUST yield cached=None & frame_scope='unqualified'")
            _check(all(r["stage_timers"]["vit_gpu_ms"] is None and r["vit_gpu_fps"] is None for r in http_res["runs"]),
                   "HTTP mode must leave unexposed vit_gpu_ms/vit_gpu_fps as None")
            _check(all(r["pure_decode_tok_s"] is None and r["e2e_wall_output_tok_s"] is not None for r in http_res["runs"]),
                   "HTTP mode without decode_ms must leave pure_decode_tok_s=None while reporting e2e_wall_output_tok_s")

            # HTTP payload capture for max_slice_nums in {1, 4, 9} + HTTP 400 fail-closed
            for ms_val in (1, 4, 9):
                seen_payloads: list[dict[str, Any]] = []
                res_http_ms = run_http_suite(
                    "http://in-memory.invalid:8000", f"Mock-HTTP-ms{ms_val}", legacy_cases[:1],
                    concurrency=2, helper_probe=True, workdir=tmp_dir,
                    max_slice_nums=ms_val, explicit_max_slice_nums=(ms_val == 9),
                    http_post_fn=_make_in_memory_http_post(
                        captured_payloads=seen_payloads, expose_cache_and_slices=True, expose_decode_ms=4.0,
                    ),
                )
                _check(len(seen_payloads) == 7, f"expected 1+4+2=7 HTTP payloads, got {len(seen_payloads)}")
                _check(all(p.get("max_slice_nums") == ms_val for p in seen_payloads),
                       f"all HTTP payloads must carry max_slice_nums={ms_val}")
                r0 = res_http_ms["runs"][0]
                _check(r0["pure_decode_tok_s"] == 6000.0 and r0["e2e_wall_output_tok_s"] < r0["pure_decode_tok_s"],
                       f"expected distinct pure_decode_tok_s vs e2e_wall_output_tok_s: {r0}")

            http400_failed = False
            try:
                run_http_suite(
                    "http://in-memory.invalid:8000", "Mock-HTTP-400", legacy_cases[:1],
                    workdir=tmp_dir, max_slice_nums=4,
                    http_post_fn=_make_in_memory_http_post(reject_http_400_on_lt_9=True),
                )
            except RuntimeError as exc:
                http400_failed = "HTTP 400" in str(exc)
            _check(http400_failed, "HTTP 400 on max_slice_nums < 9 must fail closed without fallback")

            # 8. Markdown summary rendering check
            report = {
                "schema_version": SCHEMA_VERSION,
                "mode": "self-test",
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "cases": [c.to_metadata() for c in all_cases],
                "runs": pipe_res["runs"] + http_res["runs"],
                "comparisons": [],
                "video_runs": pipe_res["video_runs"],
            }
            md = format_markdown_summary(report)
            _check("#790 Scope FPS Breakdown" in md, "Markdown missing #790 Scope FPS Breakdown")
            _check("ViT-GPU FPS" in md and "Image-Encode FPS" in md and "Raw-Frame E2E FPS" in md
                   and "TTFT FPS" in md and "Committed Turn FPS" in md,
                   "Markdown missing unconflated #790/#795 FPS columns")
            _check("Pure Decode tok/s" in md and "E2E Wall Output tok/s" in md,
                   "Markdown missing separated output tok/s columns")
            _check("E2E Stage-Timer Breakdown" in md and "resize_slice_norm" in md
                   and "arrival->FED" in md and "arrival->DONE" in md,
                   "Markdown missing E2E Stage-Timer Breakdown table")
            _check("MiniCPM-o 5.5 (In-Memory)" in md and "Mock-HTTP-Helper" in md and "Native V Video" in md,
                   "Markdown missing suite labels")

            # 9. Optional --fixture-preset CLI + deterministic vision_fixtures integration (offline/inert)
            _check(parse_args([]).fixture_preset is None, "default --fixture-preset must be None")
            for fp in FIXTURE_PRESETS:
                _check(parse_args(["--fixture-preset", fp]).fixture_preset == fp,
                       f"--fixture-preset {fp} failed to parse")
            vf = _load_vision_fixtures_module()
            f_ocr_a = vf.generate_fixture("ocr_ui", "448x448", seed=0)
            f_ocr_b = vf.generate_fixture("ocr_ui", "448x448", seed=0)
            _check(f_ocr_a.sha256 == f_ocr_b.sha256 and len(f_ocr_a.rgb_bytes) == 448 * 448 * 3,
                   "vision_fixtures ocr_ui@448x448 determinism failed")
            f_cases = generate_fixture_test_suite("photo_synthetic", cases=("minicpmo_448x448",), workdir=tmp_dir)
            _check(len(f_cases) == 1 and f_cases[0].rgb_path.stat().st_size == 448 * 448 * 3,
                   "generate_fixture_test_suite photo_synthetic failed")
            f_vid = vf.generate_fixture("screen_share_video", "1920x1080", n_frames=2, seed=0)
            _check(f_vid.expected_cache_hit_ratio == 0.75 and len(f_vid.unchanged_slice_indices) == 6,
                   f"vision_fixtures screen_share_video cache ratio mismatch: {f_vid.expected_cache_hit_ratio}")

    print(f"SELF_TEST_PASS checks={checks} failures=0 GPU=0 SUBPROCESS=0 JOURNAL=0 MODELS=0")
    return 0


def run_dry_run(
    presets: list[str],
    engine_bin: Path,
    out_json: Path,
    workdir: Path | None,
    *,
    selected_cases: tuple[str, ...] = LEGACY_RESOLUTION_CASES,
    max_slice_nums: int = MINICPMO_DEFAULT_MAX_SLICE_NUMS,
    adaptive: bool = False,
    fixture_preset: str | None = None,
    use_shm: bool = False,
) -> int:
    if fixture_preset is not None:
        cases = generate_fixture_test_suite(fixture_preset, cases=selected_cases, workdir=workdir)
    else:
        cases = generate_test_suite(workdir=workdir, cases=selected_cases)
    transport_label = "shm" if use_shm else "legacy_file"
    frame_scope = (
        "adaptive" if adaptive
        else ("reduced_slice" if int(max_slice_nums) < MINICPMO_DEFAULT_MAX_SLICE_NUMS else "fresh_full_detail")
    )
    plan = []
    for name in presets:
        cfg = MODEL_PRESETS[name]
        cmd = build_engine_serve_cmd(
            engine_bin, cfg["model"], cfg.get("vision", ""),
            cards=cfg["cards"], ctx=cfg["ctx"],
            mode=cfg.get("mode") or "lossless",
            draft_path=cfg.get("draft", ""), spec_depth=cfg.get("spec"),
            dflash_path=cfg.get("dflash", ""), mtp_depth=cfg.get("mtp"),
            kv=cfg.get("kv", ""),
        )
        plan.append({
            "preset": name,
            "label": cfg["label"],
            "arch": cfg["arch"],
            "vision_framing": cfg.get("vision_framing"),
            "transport": transport_label,
            "kv": cfg.get("kv"),
            "mode": cfg.get("mode") or "lossless",
            "max_slice_nums": int(max_slice_nums),
            "adaptive": bool(adaptive),
            "frame_scope": frame_scope,
            "fixture_preset": fixture_preset,
            "model_exists": Path(cfg["model"]).exists(),
            "vision_exists": Path(cfg["vision"]).exists() if cfg.get("vision") else None,
            "draft_exists": Path(cfg["draft"]).exists() if cfg.get("draft") else None,
            "command": cmd,
        })
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "dry-run",
        "transport": transport_label,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "engine_bin": str(engine_bin),
        "engine_exists": engine_bin.exists(),
        "max_slice_nums": int(max_slice_nums),
        "adaptive": bool(adaptive),
        "frame_scope": frame_scope,
        "fixture_preset": fixture_preset,
        "cases": [c.to_metadata() for c in cases],
        "plan": plan,
        "runs": [],
        "comparisons": [],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"engine_exists": report["engine_exists"], "cases": len(cases), "plan": plan}, indent=2))
    print(f"wrote dry-run plan to {out_json}")
    return 0


# --------------------------------------------------------------------------- CLI

def _parse_max_slice_nums(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--max-slice-nums must be an integer in 1..9, got {raw!r}") from exc
    if not (1 <= val <= 9):
        raise argparse.ArgumentTypeError(f"--max-slice-nums must be in 1..9, got {val}")
    return val


class _MaxSliceNumsAction(argparse.Action):
    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: Any, option_string: str | None = None) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, "max_slice_nums_explicit", True)


def _resolve_selected_cases(args: argparse.Namespace, presets: list[str]) -> tuple[str, ...]:
    if args.suite == "minicpmo":
        return MINICPMO_RESOLUTION_CASES
    if args.suite in ("legacy", "default"):
        return LEGACY_RESOLUTION_CASES
    if args.suite == "all":
        return ALL_RESOLUTION_CASES
    if args.cases is not None:
        return tuple(c.strip() for c in args.cases.split(",") if c.strip())
    if presets and all(MODEL_PRESETS[p].get("vision_framing") == "minicpmo5" for p in presets):
        return MINICPMO_RESOLUTION_CASES
    return LEGACY_RESOLUTION_CASES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("pipe", "http"), default="pipe", help="benchmark backend mode")
    ap.add_argument("--preset", action="append", choices=tuple(MODEL_PRESETS.keys()),
                    help="model preset(s) to benchmark; defaults to all configured presets")
    ap.add_argument("--engine-bin", type=Path, default=DEFAULT_ENGINE_BIN)
    ap.add_argument("--model", default="", help="custom GGUF path (overrides --preset)")
    ap.add_argument("--vision", default="", help="custom mmproj GGUF path")
    ap.add_argument("--vision-framing", default="", choices=("", "minicpmo5"),
                    help="optional explicit vision delimiter framing override (e.g. minicpmo5)")
    ap.add_argument("--draft", default="", help="optional draft GGUF path")
    ap.add_argument("--dflash", default="", help="optional DFlash-2 directory path")
    ap.add_argument("--mtp", type=int, default=None, help="embedded MTP depth")
    ap.add_argument("--spec", type=int, default=None, help="speculative depth")
    ap.add_argument("--kv", default="", help="optional KV cache type override (e.g. f16)")
    ap.add_argument("--cards", default="4", help="card or comma-separated cards (e.g. 4 or 4,5)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--engine-mode", choices=("lossless", "balanced", "speed"), default=None,
                    help="override preset engine mode (defaults to preset mode or lossless)")
    ap.add_argument("--max-slice-nums", type=_parse_max_slice_nums, action=_MaxSliceNumsAction,
                    default=MINICPMO_DEFAULT_MAX_SLICE_NUMS,
                    help="MiniCPM-o 5.5 max slice count (1..9; strict default 9 full-detail)")
    ap.set_defaults(max_slice_nums_explicit=False)
    ap.add_argument("--adaptive", action="store_true",
                    help="mark run as #790 adaptive scope (never mixed into fresh_full_detail summary)")
    ap.add_argument("--shm", action="store_true", default=False,
                    help="opt-in zero-tempfile SHM raw-RGB24 ring transport (SR/IS/SR_CLOSE; requires @@CAP shm_ring=1; default off = legacy file-staged I)")
    ap.add_argument("--label", default="", help="display label for custom model")
    ap.add_argument("--suite", choices=("default", "legacy", "minicpmo", "all"), default=None,
                    help="named resolution suite alias (e.g. --suite minicpmo for all 5 MiniCPM-o 5.5 resolutions)")
    ap.add_argument("--fixture-preset", choices=FIXTURE_PRESETS, default=None,
                    help="optional deterministic fixture preset from vision_fixtures.py (default: built-in cases)")
    ap.add_argument("--cases", default=None, help="comma-separated resolution cases")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--seq-burst", type=int, default=4, help="sequential distinct frames for burst test")
    ap.add_argument("--video-frames", type=int, default=0,
                    help="opt-in native V video case: N synthetic STEP-n frames vs an N-frame I burst (0 = off)")
    ap.add_argument("--video-size", type=int, default=512, help="square side of the synthetic video frames")
    ap.add_argument("--compare-xmx", action="store_true", help="compare B70_VIT_XMX=0 vs B70_VIT_XMX=1 parity & speedup")
    ap.add_argument("--prof", action="store_true", help="enable B70_PROF=1 stage breakdown")
    ap.add_argument("--server-url", default="http://127.0.0.1:8000", help="HTTP mode base URL")
    ap.add_argument("--detail", choices=("auto", "low", "high"), default="high")
    ap.add_argument("--concurrency", type=int, default=1, help="HTTP concurrent request threads")
    ap.add_argument("--helper-probe", action="store_true", help="measure cold vs warm SHA-256 cached helper follow-up")
    ap.add_argument("--timeout", type=float, default=180.0, help="per-command / HTTP timeout in seconds")
    ap.add_argument("--workdir", type=Path, default=None, help="directory for generated test images (default /dev/shm)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="output receipt JSON path")
    ap.add_argument("--markdown-out", type=Path, default=None, help="optional Markdown summary output path")
    ap.add_argument("--dry-run", action="store_true", help="generate images, verify paths, emit plan without running GPU")
    ap.add_argument("--self-test", action="store_true", help="run strictly offline/inert CPU self-test")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(workdir=args.workdir)

    presets = args.preset or (list(MODEL_PRESETS.keys()) if args.dry_run else ["qwen3.5-4b", "inkling-2-mini", "qwen3.8-27b-tp1", "gemma-4-12b"])
    selected_cases = _resolve_selected_cases(args, presets)

    if args.dry_run:
        return run_dry_run(
            presets, args.engine_bin, args.out, args.workdir,
            selected_cases=selected_cases,
            max_slice_nums=args.max_slice_nums,
            adaptive=args.adaptive,
            fixture_preset=args.fixture_preset,
            use_shm=args.shm,
        )

    if args.fixture_preset is not None:
        cases = generate_fixture_test_suite(args.fixture_preset, cases=selected_cases, workdir=args.workdir)
    else:
        cases = generate_test_suite(workdir=args.workdir, cases=selected_cases)
    all_runs: list[dict[str, Any]] = []
    all_comps: list[dict[str, Any]] = []
    suites: list[dict[str, Any]] = []
    if args.video_frames < 0:
        raise SystemExit("--video-frames must be >= 0")

    if args.mode == "pipe":
        targets: list[dict[str, Any]] = []
        if args.model:
            targets.append({
                "label": args.label or Path(args.model).stem,
                "model": args.model,
                "vision": args.vision,
                "vision_framing": args.vision_framing,
                "kv": args.kv,
                "draft": args.draft,
                "dflash": args.dflash,
                "mtp": args.mtp,
                "spec": args.spec,
                "cards": args.cards,
                "ctx": args.ctx,
                "env": {},
            })
        else:
            for p in presets:
                cfg = MODEL_PRESETS[p]
                if not cfg.get("vision"):
                    print(f"SKIP {p}: no native --vision mmproj (use --mode http for --vision-helper)", file=sys.stderr)
                    continue
                if not Path(cfg["model"]).exists() or not Path(cfg["vision"]).exists():
                    print(f"SKIP {p}: missing model/vision file on disk", file=sys.stderr)
                    continue
                targets.append(cfg)

        for cfg in targets:
            cmd = build_engine_serve_cmd(
                args.engine_bin, cfg["model"], cfg["vision"],
                cards=cfg["cards"], ctx=cfg["ctx"], mode=args.engine_mode or cfg.get("mode") or "lossless",
                draft_path=cfg.get("draft", ""), spec_depth=cfg.get("spec"),
                dflash_path=cfg.get("dflash", ""), mtp_depth=cfg.get("mtp"),
                kv=args.kv or cfg.get("kv", ""),
            )
            base_env = dict(cfg.get("env", {}))
            if args.prof:
                base_env["B70_PROF"] = "1"
            framing = args.vision_framing or cfg.get("vision_framing", "")
            if args.compare_xmx:
                simt_res = run_pipe_suite(
                    cmd, cfg["label"], cases, env={**base_env, "B70_VIT_XMX": "0"},
                    variant="simt", max_tokens=args.max_tokens, seq_burst=args.seq_burst,
                    timeout_s=args.timeout, workdir=args.workdir,
                    video_frames=args.video_frames, video_size=args.video_size,
                    vision_framing=framing, max_slice_nums=args.max_slice_nums,
                    adaptive=args.adaptive, use_shm=args.shm,
                )
                xmx_res = run_pipe_suite(
                    cmd, cfg["label"], cases, env={**base_env, "B70_VIT_XMX": "1"},
                    variant="xmx", max_tokens=args.max_tokens, seq_burst=args.seq_burst,
                    timeout_s=args.timeout, workdir=args.workdir,
                    video_frames=args.video_frames, video_size=args.video_size,
                    vision_framing=framing, max_slice_nums=args.max_slice_nums,
                    adaptive=args.adaptive, use_shm=args.shm,
                )
                comps = compare_xmx_vs_simt(simt_res, xmx_res)
                suites.extend([simt_res, xmx_res])
                all_runs.extend(simt_res["runs"] + xmx_res["runs"])
                all_comps.extend(comps)
            else:
                res = run_pipe_suite(
                    cmd, cfg["label"], cases, env=base_env,
                    variant="xmx", max_tokens=args.max_tokens, seq_burst=args.seq_burst,
                    timeout_s=args.timeout, workdir=args.workdir,
                    video_frames=args.video_frames, video_size=args.video_size,
                    vision_framing=framing, max_slice_nums=args.max_slice_nums,
                    adaptive=args.adaptive, use_shm=args.shm,
                )
                suites.append(res)
                all_runs.extend(res["runs"])
    else:
        label = args.label or "HTTP Vision Server"
        res = run_http_suite(
            args.server_url, label, cases, detail=args.detail,
            max_tokens=args.max_tokens, concurrency=args.concurrency,
            helper_probe=args.helper_probe, timeout_s=args.timeout, workdir=args.workdir,
            max_slice_nums=args.max_slice_nums, adaptive=args.adaptive,
            explicit_max_slice_nums=bool(getattr(args, "max_slice_nums_explicit", False)),
        )
        suites.append(res)
        all_runs.extend(res["runs"])

    transport_label = ("shm" if args.shm else "legacy_file") if args.mode == "pipe" else "http"
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": args.mode,
        "transport": transport_label,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "max_slice_nums": int(args.max_slice_nums),
        "adaptive": bool(args.adaptive),
        "cases": [c.to_metadata() for c in cases],
        "suites": suites,
        "runs": all_runs,
        "scope_summary": summarize_scope_metrics(all_runs),
        "comparisons": all_comps,
    }
    if args.video_frames > 0:
        report["video_runs"] = [v for suite in suites for v in suite.get("video_runs", [])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = format_markdown_summary(report)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\nwrote receipt JSON to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
