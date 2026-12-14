#!/usr/bin/env python3
"""Sequential idle-box headline sweep for the Arcane v1.6-universal decode chart.

Runs every headline lane one after another on idle B70 cards with the native
`build/arcane` binary, takes the mean decode tok/s over three fixed prompts
(code, math, prose) at gen=256 / ctx=8192 / temp=0, checks the kernel log for
new GPU fault lines, and writes a receipts JSON that
`scripts/render_arcane_v16_chart.py --input` reads directly.

A number is accepted only when the engine's own DECODE line confirms the
requested lane: `mode=`, `kv=`, `tp=`, `slots=1` and the draft (`dflash2=7`,
`mtp=3` with speculative steps, or `mtp=0`). `--extra-args` may not carry any
flag that changes those (`--kv`, `--mode`, `--spec`, `--dflash`, `--draft`,
`--cards`, `--model`, ...). The kernel log is followed from a journal cursor
(or a monotonic timestamp when no cursor is available) while each engine runs;
if the log stops being readable the sweep fails instead of reporting zero
faults. A timeout or a fault stops the sweep at once.

Every number in the output comes from a run in this sweep. A lane whose model
files are missing prints an explicit `SKIPPED` line and is left as null
("not yet measured") on the chart. A lane that fails, times out or faults is
recorded as a failure with a null value, never as a number.

Usage:
  bench_arcane_v16_chart_sweep.py --dry-run                 # print every command, check paths, exit 0
  bench_arcane_v16_chart_sweep.py --out-json R.json --out-chart C.png
  bench_arcane_v16_chart_sweep.py --lanes qwen4-xebit4-1x,inkling-1x --gen 256
  bench_arcane_v16_chart_sweep.py --list-lanes

Long sweeps belong in their own systemd user unit (AGENTS.md "Process
Hygiene"); this script never starts a server and leaves the cards empty.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = REPO_ROOT / "arcane/build/b70_engine"
DEFAULT_MODELS = Path("/mnt/fast-ai/llm-models")
RENDERER = REPO_ROOT / "scripts/render_arcane_v16_chart.py"

SERIES_KEYS = ("lossless", "balanced", "speed")
SECTION_QWEN4 = "Qwen4-35B-A3B + DFlash-2"
SECTION_STACK = "Flagship Multi-Model Stack"

# Fixed, unpicked prompts: one per class, identical for every lane. Their hash
# is written into the receipt so a later sweep can prove it used the same set.
PROMPTS: dict[str, str] = {
    "code": ("Write a Python function that parses an ISO-8601 date string without using "
             "the datetime module, validates month and day ranges including leap years, "
             "and returns a (year, month, day) tuple. Include docstrings and unit tests."),
    "math": ("A tank holds 1200 litres. Pipe A fills it in 6 hours, pipe B fills it in "
             "4 hours, and a drain empties it in 12 hours. If all three are opened at once "
             "on an empty tank, how long until it is full? Show every step of the working."),
    "prose": ("Write a short essay explaining to a general reader why a city might choose "
              "to replace street parking with protected bike lanes, covering the costs, "
              "the benefits, and the objections local shop owners usually raise."),
}

# Kernel-log signatures counted as GPU faults (specific strings only; AGENTS.md
# campaign rule 5 warns against generic words such as "hang").
FAULT_RE = re.compile(
    r"Fault response|CAT error|[Ee]ngine reset|GT\d*: reset|GPU HANG|devcoredump|"
    r"device coredump|xe .*Timedout job|xe .*TDR",
)

DECODE_RE = re.compile(r"^DECODE\s+(\d+)\s+tok in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)(.*)$", re.M)
SPEC_VALUE_RE = re.compile(r"^(\d+)(\(adapt\))?$")

# Engine flags that decide what a row means. They come only from the lane table;
# `--extra-args` may not override them (b70_engine.cpp lets --kv q8_0 downgrade a
# requested lossless run to balanced, --cards changes the topology, and so on).
LANE_OWNED_FLAGS = frozenset({
    "--model", "-m", "--cards", "--card", "--mode", "--quality", "--kv", "--spec", "--dflash",
    "--mtp-weights", "--draft", "--mtp", "--mtp-adaptive", "--no-mtp-adaptive", "--ple",
    "--ctx", "-c", "--gen", "--temp", "--chat", "--prompt", "-p", "--slots", "--wide", "--wide-bench",
    "--system", "--tokens", "--prompt-ids", "--think", "--no-think", "--reasoning-effort", "--effort",
    "--vision", "--cache-load", "--cache-save", "--decode-wire", "--speed-topk", "--speed-delta",
    "--repeat-penalty", "--repeat-last-n", "--top-p", "--top-k", "--min-p", "--seed",
    "--mtp-tau", "--mtp-tau-cum", "--mtp-tau-skip", "--mtp-depth-decay", "--mtp-drop-tail",
    "--no-mtp-drop-tail", "--mtp-min-nd", "--serve", "--decode", "--tokenize-only", "--print-dispatch",
})
PREFILL_RE = re.compile(r"^PREFILL\s+(\d+)\s+tok in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", re.M)


# --------------------------------------------------------------------------- lanes

@dataclass(frozen=True)
class Lane:
    key: str                 # CLI id, e.g. qwen4-xebit4-2x
    section: str             # chart section title
    label: str               # chart row label
    cards: int
    model: str               # path relative to --models-root (or absolute)
    modes: tuple[str, ...]
    extra: tuple[str, ...] = ()          # extra engine args; "{models}" is substituted
    require: tuple[str, ...] = ()        # extra files that must exist (relative to --models-root)
    note: str = ""
    # What the engine must report on its DECODE line for a number to count.
    spec_kind: str | None = None         # "dflash2" | "mtp" | None (no draft: mtp=0)
    spec_depth: int = 0                  # --spec value (Inkling: engine default 7 with --draft)
    kv_balanced: str = "q8_0"            # KV the engine runs in balanced/speed (Inkling keeps f16)
    weight_format: str = ""              # "xebit4" | "bf16" | "" (no extra format check)

    def expected_kv(self, mode: str) -> str:
        return "f16" if mode == "lossless" else self.kv_balanced


def _lanes() -> list[Lane]:
    all3 = ("lossless", "balanced", "speed")
    two = ("lossless", "balanced")
    df2 = ("--dflash", "{models}/Qwen4-35B-A3B-Dflash2", "--spec", "7")
    df2_req = ("Qwen4-35B-A3B-Dflash2/model.safetensors", "Qwen4-35B-A3B-Dflash2/config.json")
    df2_spec = dict(spec_kind="dflash2", spec_depth=7)
    xb4 = "Qwen4-35B-A3B-XeBit4"
    # ngram_bf16.gguf is the BF16 PLE table. Without it the engine silently falls back to
    # ngram_int8_row128.bin (shared/safetensors.hpp), which is not the lossless row's table.
    xb4_req = (f"{xb4}/config.json", f"{xb4}/model.safetensors.index.json", f"{xb4}/ngram_bf16.gguf")
    xb4_args = (*df2, "--ple", f"{{models}}/{xb4}/ngram_bf16.gguf")
    ud4 = "Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    ud4_req = ("Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",)
    iq3 = "Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    iq3_req = ("Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf",)
    ink = "Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf"
    ink_df = ("--draft", "{models}/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf")
    ink_req = ("Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf",)
    q38 = "qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf"
    q38_mtp = ("--draft", "{models}/qwen3.8-27b-gguf/mtp-Qwen3.8-27B-Q4_0.gguf", "--spec", "3")
    q38_req = ("qwen3.8-27b-gguf/mtp-Qwen3.8-27B-Q4_0.gguf",)
    gem = "gemma4-26b-a4b-it-q8-gguf/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf"
    gem_mtp = ("--draft", "{models}/gemma4-26b-a4b-it-q8-gguf/MTP/gemma-4-26B-A4B-it-Q4_0-MTP.gguf", "--spec", "3")
    gem_req = ("gemma4-26b-a4b-it-q8-gguf/MTP/gemma-4-26B-A4B-it-Q4_0-MTP.gguf",)
    bon = "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
    bon_mtp = ("--spec", "3")
    dsv = "DeepSeek-V4.1-Flash-1017-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf"
    dsv_draft = ("--draft", "{models}/DeepSeek-V4.1-Flash-1017-GGUF/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf", "--spec", "5")
    dsv_req = (
        *(f"DeepSeek-V4.1-Flash-1017-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-{i:05d}-of-00006.gguf"
          for i in range(2, 7)),
        "DeepSeek-V4.1-Flash-1017-GGUF/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf",
    )
    return [
        Lane("qwen4-xebit4-1x", SECTION_QWEN4, "1× B70 · XeBit4 (4-bit)", 1, xb4, all3, xb4_args,
             xb4_req + df2_req, weight_format="xebit4", **df2_spec),
        Lane("qwen4-xebit4-2x", SECTION_QWEN4, "2× B70 · XeBit4 (4-bit)", 2, xb4, all3, xb4_args,
             xb4_req + df2_req, weight_format="xebit4", **df2_spec),
        Lane("qwen4-xebit4-4x", SECTION_QWEN4, "4× B70 · XeBit4 (4-bit)", 4, xb4, all3, xb4_args,
             xb4_req + df2_req, weight_format="xebit4", **df2_spec),
        Lane("qwen4-ud4-1x", SECTION_QWEN4, "1× B70 · UD-Q4_K_XL (GGUF)", 1, ud4, all3, df2, ud4_req + df2_req,
             **df2_spec),
        Lane("qwen4-ud4-2x", SECTION_QWEN4, "2× B70 · UD-Q4_K_XL (GGUF)", 2, ud4, all3, df2, ud4_req + df2_req,
             **df2_spec),
        Lane("qwen4-iq3s-1x", SECTION_QWEN4, "1× B70 · GSQ-RCO-IQ3_S (16.8 GiB)", 1, iq3, all3, df2,
             iq3_req + df2_req, **df2_spec),
        Lane("qwen4-iq3s-2x", SECTION_QWEN4, "2× B70 · GSQ-RCO-IQ3_S (16.8 GiB)", 2, iq3, all3, df2,
             iq3_req + df2_req, **df2_spec),
        # No full-BF16 Qwen4 checkpoint is on this box as of 2026-12-11; the
        # lane is listed so it SKIPs loudly and picks up --bf16-model when one lands.
        # Whatever path is used must pass check_bf16_checkpoint (not XeBit4, not quantized).
        Lane("qwen4-bf16-4x", SECTION_QWEN4, "4× B70 · Full BF16 (unquantized)", 4,
             "Qwen4-35B-A3B-BF16", ("lossless",), df2, df2_req, note="override with --bf16-model",
             weight_format="bf16", **df2_spec),
        # Inkling-2-Mini keeps an FP16 KV cache in every mode (model_factories.hpp kv_name()):
        # its Balanced row is partial TP sums / NVFP4 DPAS, not KV8, and b70_engine prints mtp=7(adapt).
        Lane("inkling-1x", SECTION_STACK, "1× B70 · Inkling-2-Mini + DFlash-2", 1, ink, two, ink_df, ink_req,
             kv_balanced="f16", spec_kind="mtp", spec_depth=7),
        Lane("inkling-2x", SECTION_STACK, "2× B70 · Inkling-2-Mini + DFlash-2", 2, ink, two, ink_df, ink_req,
             kv_balanced="f16", spec_kind="mtp", spec_depth=7),
        Lane("inkling-4x", SECTION_STACK, "4× B70 · Inkling-2-Mini + DFlash-2", 4, ink, two, ink_df, ink_req,
             kv_balanced="f16", spec_kind="mtp", spec_depth=7),
        Lane("qwen38-1x", SECTION_STACK, "1× B70 · Qwen3.8-27B Q4_K_M + MTP", 1, q38, two, q38_mtp, q38_req,
             spec_kind="mtp", spec_depth=3),
        Lane("qwen38-2x", SECTION_STACK, "2× B70 · Qwen3.8-27B Q4_K_M + MTP", 2, q38, two, q38_mtp, q38_req,
             spec_kind="mtp", spec_depth=3),
        Lane("gemma4-1x", SECTION_STACK, "1× B70 · Gemma-4 26B-A4B + MTP", 1, gem, two, gem_mtp, gem_req,
             spec_kind="mtp", spec_depth=3),
        Lane("gemma4-2x", SECTION_STACK, "2× B70 · Gemma-4 26B-A4B + MTP", 2, gem, two, gem_mtp, gem_req,
             spec_kind="mtp", spec_depth=3),
        Lane("bonsai-1x", SECTION_STACK, "1× B70 · Ternary-Bonsai-2.5-27B + MTP", 1, bon, two, bon_mtp, (),
             spec_kind="mtp", spec_depth=3),
        # DeepSeek-V4.1-Flash keeps an FP16 KV cache in Balanced (Balanced activates MoE/Dense/MLA/DSpark XMX DPAS).
        Lane("deepseek41-6x", SECTION_STACK, "6× B70 · DeepSeek-V4.1-Flash 748B + DSpark", 6, dsv, two, dsv_draft,
             dsv_req, kv_balanced="f16", spec_kind="dspark", spec_depth=5),
    ]


LANES = _lanes()
SECTION_ORDER = (SECTION_QWEN4, SECTION_STACK)


# --------------------------------------------------------------------------- parsing

def parse_engine_output(text: str) -> dict:
    """Pull the last PREFILL/DECODE lines out of one engine run.

    Returns {"decode_tps", "decode_tokens", "decode_ms", "decode_tail",
    "prefill_tps", "prefill_tokens", "prefill_ms"}; missing lines give None.
    """
    out: dict = {k: None for k in ("decode_tps", "decode_tokens", "decode_ms", "decode_tail",
                                    "prefill_tps", "prefill_tokens", "prefill_ms")}
    # The engine prints its token IDs and generated text after the timings.
    # A line of generated text can itself look like an engine receipt.
    text = re.split(r"^(?:TOKENS|TEXT) ", text, maxsplit=1, flags=re.M)[0]
    dec = DECODE_RE.findall(text)
    if dec:
        n, ms, tps, tail = dec[-1]
        out.update(decode_tokens=int(n), decode_ms=float(ms), decode_tps=float(tps), decode_tail=tail.strip())
    pre = PREFILL_RE.findall(text)
    if pre:
        n, ms, tps = pre[-1]
        out.update(prefill_tokens=int(n), prefill_ms=float(ms), prefill_tps=float(tps))
    return out


def parse_decode_tail(tail: str | None) -> dict:
    """Split the bracketed DECODE tail into fields.

    "[kv=f16, tp=2, slots=1, dflash2=7, steps=60, ..., mode=balanced, wire=bf16]" ->
    {"kv": "f16", "tp": "2", "slots": "1", "dflash2": "7", "steps": "60", ..., "mode": "balanced", ...}.
    Bare words (no "=") are kept under "_flags".
    """
    out: dict = {"_flags": []}
    body = (tail or "").strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    for part in (p.strip() for p in body.split(",")):
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip()
            if k in out:
                raise ValueError(f"duplicate DECODE field {k}")
            out[k] = v.strip()
        else:
            out["_flags"].append(part)
    return out


def validate_decode(lane: Lane, mode: str, tail: str | None) -> list[str]:
    """Problems between what the engine reported and what this row claims; [] means the number may count."""
    try:
        f = parse_decode_tail(tail)
    except ValueError as e:
        return [str(e)]
    problems = []

    def want(key: str, expect: str) -> None:
        got = f.get(key)
        if got != expect:
            problems.append(f"{key}={got if got is not None else '<missing>'} (expected {expect})")

    want("mode", mode)
    want("kv", lane.expected_kv(mode))
    want("tp", str(lane.cards))
    want("slots", "1")
    if lane.spec_kind is None:
        for k in ("dflash2", "dspark", "steps"):
            if k in f:
                problems.append(f"{k}={f[k]} (lane has no draft)")
        want("mtp", "0")
    else:
        others = tuple(k for k in ("mtp", "dflash2", "dspark") if k != lane.spec_kind)
        m = SPEC_VALUE_RE.match(f.get(lane.spec_kind, ""))
        for other in others:
            if other in f:
                problems.append(f"{other}={f[other]} (expected {lane.spec_kind}={lane.spec_depth})")
        if not m or m.group(1) != str(lane.spec_depth):
            problems.append(f"{lane.spec_kind}={f.get(lane.spec_kind, '<missing>')} (expected {lane.spec_depth})")
        elif m.group(2) and lane.spec_kind != "mtp":
            problems.append(f"{lane.spec_kind}={f[lane.spec_kind]} (adaptive depth not expected)")
        if not re.fullmatch(r"[1-9][0-9]*", f.get("steps", "")):
            problems.append("no positive speculative step count reported")
    return problems


def check_extra_args(extra: str) -> list[str]:
    """Return the lane-owned flags found in --extra-args (also catches --flag=value)."""
    try:
        toks = shlex.split(extra)
    except ValueError as e:
        return [f"unparseable ({e})"]
    bad = []
    for t in toks:
        name = t.split("=", 1)[0] if t.startswith("-") else None
        if name in LANE_OWNED_FLAGS:
            bad.append(t)
    return bad


# --------------------------------------------------------------------------- weight formats

GGUF_FTYPE_BF16 = 32   # llama.cpp LLAMA_FTYPE_MOSTLY_BF16


def gguf_weight_types(path: Path) -> tuple[int | None, set[int]]:
    """Read the declared file type and actual tensor types without reading weight data."""
    import struct
    scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    with open(path, "rb") as fh:
        def rd(fmt):
            n = struct.calcsize(fmt)
            b = fh.read(n)
            if len(b) != n:
                raise ValueError("truncated GGUF header")
            return struct.unpack(fmt, b)[0]

        def rd_name():
            n = rd("<Q")
            if n > 65535:
                raise ValueError("invalid GGUF name length")
            name = fh.read(n)
            if len(name) != n:
                raise ValueError("truncated GGUF name")
            return name.decode("utf-8")

        def skip(t):
            if t in scalar:
                rd(scalar[t])
            elif t == 8:
                fh.seek(rd("<Q"), 1)
            elif t == 9:
                et, n = rd("<I"), rd("<Q")
                if et in scalar:
                    fh.seek(struct.calcsize(scalar[et]) * n, 1)
                elif et == 8:
                    for _ in range(n):
                        skip(et)
                else:
                    raise ValueError(f"invalid GGUF array element type {et}")
            else:
                raise ValueError(f"unknown GGUF value type {t}")

        if fh.read(4) != b"GGUF" or rd("<I") not in (2, 3):
            raise ValueError("not a supported GGUF file")
        n_tensors = rd("<Q")
        n_kv = rd("<Q")
        file_type = None
        for _ in range(n_kv):
            key, t = rd_name(), rd("<I")
            if key == "general.file_type" and t == 4:
                file_type = rd("<I")
            else:
                skip(t)
        types = set()
        for _ in range(n_tensors):
            rd_name()
            dims = rd("<I")
            if not 1 <= dims <= 4:
                raise ValueError(f"invalid GGUF tensor rank {dims}")
            fh.seek(8 * dims, 1)
            types.add(rd("<I"))
            rd("<Q")  # tensor data offset
        return file_type, types


def check_xebit4_checkpoint(path: Path) -> list[str]:
    """[] when `path` is an XeBit4 directory checkpoint (config.json quantization_config xebit_qwen4/1)."""
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"cannot read {path / 'config.json'}: {e}"]
    qc = cfg.get("quantization_config") if isinstance(cfg, dict) else None
    fmt = qc.get("format_version") if isinstance(qc, dict) else None
    return [] if fmt == "xebit_qwen4/1" else [f"config.json format_version={fmt!r}, expected 'xebit_qwen4/1'"]


def check_bf16_checkpoint(path: Path) -> list[str]:
    """[] when `path` really is an unquantized BF16 checkpoint.

    Check the tensor types in each shard the engine loads. Qwen4 uses F32 for
    some parameters and I64 for three PLE lookup vectors in safetensors.
    """
    if path.is_file():
        split = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.gguf", path.name)
        siblings = [path]
        if split:
            count = int(split[2])
            siblings = [path.with_name(f"{split[1]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
            if path not in siblings:
                return ["invalid GGUF shard index"]
        dtypes = set()
        for shard in siblings:
            try:
                ft, types = gguf_weight_types(shard)
            except (OSError, OverflowError, ValueError) as e:
                return [f"cannot read GGUF header of {shard.name}: {e}"]
            if (shard == path or ft is not None) and ft != GGUF_FTYPE_BF16:
                return [f"{shard.name}: GGUF general.file_type={ft}, expected {GGUF_FTYPE_BF16} (BF16)"]
            dtypes.update(types)
        if 30 not in dtypes or dtypes - {0, 30}:  # GGML_F32 = 0, GGML_BF16 = 30
            return [f"expected BF16 GGUF weights, found tensor types {sorted(dtypes)}"]
        return []
    if not path.is_dir():
        return ["not a file or directory"]
    problems = []
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"cannot read {path / 'config.json'}: {e}"]
    if not isinstance(cfg, dict):
        return ["invalid config.json"]
    if cfg.get("quantization_config") is not None:
        return ["quantized checkpoint (quantization_config present)"]
    if (path / "ngram_int8_row128.bin").is_file() and not (path / "ngram_bf16.gguf").is_file():
        return ["would load INT8 PLE from ngram_int8_row128.bin"]
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map or not all(
                isinstance(s, str) and s for s in weight_map.values()
            ):
                raise ValueError("invalid weight_map")
            shards = sorted({path / s for s in weight_map.values()})
        except (OSError, ValueError, KeyError, TypeError) as e:
            return [f"cannot read {index}: {e}"]
    else:
        shards = [path / "model.safetensors"]
    dtypes: set[str] = set()
    for sh in shards:
        try:
            with open(sh, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                if not 0 < n <= (256 << 20):
                    raise ValueError(f"header length {n}")
                raw = fh.read(n)
                if len(raw) != n:
                    raise ValueError("truncated safetensors header")
                hdr = json.loads(raw)
            if not isinstance(hdr, dict):
                raise ValueError("invalid safetensors header")
            for name, tensor in hdr.items():
                if name == "__metadata__":
                    continue
                if not isinstance(tensor, dict) or not isinstance(tensor.get("dtype"), str):
                    raise ValueError(f"invalid tensor metadata for {name}")
                dtype = tensor["dtype"]
                if dtype == "I64" and name.endswith((
                    ".ple.ple_embedding.layer_multipliers", ".ple.ple_embedding.ngram_heads_offsets",
                    ".ple.ple_embedding.ngram_heads_vocab_sizes",
                )):
                    continue
                dtypes.add(dtype)
        except (OSError, ValueError) as e:
            problems.append(f"cannot read safetensors header of {sh.name}: {e}")
    if "BF16" not in dtypes:
        problems.append(f"no BF16 tensors (dtypes {sorted(dtypes)})")
    odd = sorted(d for d in dtypes if d not in ("BF16", "F32"))
    if odd:
        problems.append(f"non-BF16 tensor dtypes {odd}")
    return problems


def check_weight_format(lane: Lane, model: Path) -> list[str]:
    if lane.weight_format == "xebit4":
        return check_xebit4_checkpoint(model)
    if lane.weight_format == "bf16":
        return check_bf16_checkpoint(model)
    return []


# --------------------------------------------------------------------------- kernel log

def count_faults(lines: list[str]) -> list[str]:
    return [ln for ln in lines if FAULT_RE.search(ln)]


class KernelLogLost(RuntimeError):
    """The kernel log stopped being readable, or lines past the boundary may have been lost."""


JOURNAL_CMD = ["journalctl", "-k", "-b", "--no-pager", "-q", "-o", "json", "--all"]
MONO_TS_RE = re.compile(r"^\[\s*(\d+\.\d+)\]")


def _run_log_cmd(cmd: list[str]) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return None


def journal_records(stdout: str) -> list[tuple[str, str]]:
    records = []
    try:
        for line in stdout.splitlines():
            entry = json.loads(line)
            cursor, message = entry["__CURSOR"], entry["MESSAGE"]
            if isinstance(message, list):  # journalctl encodes binary fields as byte arrays
                message = bytes(message).decode("utf-8", "replace")
            if not isinstance(cursor, str) or not cursor or not isinstance(message, str):
                raise ValueError("invalid cursor or message")
            records.append((cursor, message))
    except (KeyError, TypeError, ValueError) as exc:
        raise KernelLogLost(f"invalid kernel journal record: {exc}") from exc
    return records


def monotonic_delta(boundary: dict, lines: list[str]) -> tuple[dict, list[str]]:
    """Find the previous timestamp and verify its records still precede the new ones."""
    records: list[tuple[float, str]] = []
    for line in lines:
        match = MONO_TS_RE.match(line)
        if match:
            ts = float(match.group(1))
            if records and ts < records[-1][0]:
                raise KernelLogLost(f"{boundary['source']}: kernel timestamps moved backwards")
            records.append((ts, line))
        elif records:
            ts, message = records[-1]
            records[-1] = ts, message + "\n" + line
    if not records:
        raise KernelLogLost(f"{boundary['source']}: no timestamped lines")
    new = []
    if "ts" in boundary:
        ts, anchor = boundary["ts"], boundary["records_at_ts"]
        pos = next((i for i, (t, _) in enumerate(records) if t == ts), len(records))
        if records[pos:pos + len(anchor)] != [(ts, line) for line in anchor]:
            raise KernelLogLost(f"{boundary['source']}: previous log boundary is missing or changed")
        new = [line for _, line in records[pos + len(anchor):]]
    last = records[-1][0]
    return dict(boundary, ts=last, records_at_ts=[line for ts, line in records if ts == last]), new


def read_kernel_log_since(boundary: dict | None) -> tuple[dict, list[str]]:
    """Establish a boundary, or read past a verified boundary using the same source."""
    if boundary is None:
        r = _run_log_cmd(JOURNAL_CMD + ["-n", "1"])
        if r is not None and r.returncode == 0:
            entries = journal_records(r.stdout)
            if entries:
                return {"kind": "cursor", "source": "journalctl -k (cursor)", "cursor": entries[-1][0]}, []
        for src, cmd in (("journalctl -k (monotonic)", ["journalctl", "-k", "-b", "--no-pager", "-q",
                                                        "-o", "short-monotonic"]),
                         ("dmesg (monotonic)", ["dmesg"])):
            r = _run_log_cmd(cmd)
            if r is not None and r.returncode == 0 and r.stdout.strip():
                b = {"kind": "monotonic", "source": src, "cmd": cmd}
                return monotonic_delta(b, r.stdout.splitlines())
        raise KernelLogLost("cannot read the kernel log (journalctl -k or dmesg)")
    if boundary["kind"] == "cursor":
        # Inclusive seeking lets us verify the exact anchor. If the anchor was
        # vacuumed, journald may seek to the closest surviving entry instead.
        cursor = boundary["cursor"]
        r = _run_log_cmd(JOURNAL_CMD + [f"--cursor={cursor}"])
        if r is None or r.returncode != 0:
            err = (r.stderr.strip() if r is not None else "") or "journalctl failed"
            raise KernelLogLost(f"journalctl -k --cursor: {err}")
        entries = journal_records(r.stdout)
        if not entries or entries[0][0] != cursor:
            raise KernelLogLost("previous kernel journal cursor is missing")
        return dict(boundary, cursor=entries[-1][0]), [message for _, message in entries[1:]]
    r = _run_log_cmd(boundary["cmd"])
    if r is None or r.returncode != 0:
        raise KernelLogLost(f"{boundary['source']}: became unreadable")
    return monotonic_delta(boundary, r.stdout.splitlines())


class FaultWatch:
    """Fault-signature lines that appear in the kernel log after construction.

    Uses a cursor/timestamp boundary, not line counts, so rotation cannot hide a
    new fault behind an old one disappearing. Raises KernelLogLost if coverage is lost.
    """

    def __init__(self) -> None:
        self.boundary, _ = read_kernel_log_since(None)
        self.source = self.boundary["source"]
        self.total_new = 0

    def delta(self) -> list[str]:
        self.boundary, lines = read_kernel_log_since(self.boundary)
        new = count_faults(lines)
        self.total_new += len(new)
        return new


# --------------------------------------------------------------------------- preflight

def missing_libraries(binary: Path) -> list[str]:
    """Report missing libraries or an inconclusive dependency check."""
    try:
        with binary.open("rb") as stream:
            header = stream.read(256)
        if header.startswith(b"#!"):
            interpreter = os.fsdecode(header.splitlines()[0][2:]).strip().split()[0]
            return [] if os.access(interpreter, os.X_OK) else [f"missing interpreter {interpreter}"]
        if not header.startswith(b"\x7fELF"):
            return ["unrecognized executable format"]
    except (OSError, IndexError) as exc:
        return [f"cannot inspect executable: {exc}"]
    r = _run_log_cmd(["ldd", str(binary)])
    if r is None:
        return ["ldd failed or timed out"]
    output = (r.stdout + "\n" + r.stderr).strip()
    missing = [ln.split("=>")[0].strip() for ln in output.splitlines() if "not found" in ln]
    if missing:
        return missing
    if r.returncode != 0 and "statically linked" not in output:
        return [output or f"ldd exited {r.returncode}"]
    return []


def _fdinfo_vram_bytes(fdinfo: Path) -> int | None:
    unit = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
    try:
        text = fdinfo.read_text()
    except OSError:
        return None
    total = 0
    for ln in text.splitlines():
        if ln.startswith(("drm-resident-vram", "drm-resident-local")):
            parts = ln.split(":", 1)[1].split()
            if parts:
                total += int(parts[0]) * unit.get(parts[1] if len(parts) > 1 else "B", 1)
    return total


def gpu_render_holders() -> list[dict]:
    """Other processes holding a /dev/dri/renderD* node, with their resident VRAM where readable.

    Only processes this user may inspect are visible; container-root jobs are not.
    """
    me = os.getpid()
    out = {}
    for proc in Path("/proc").glob("[0-9]*"):
        if int(proc.name) == me:
            continue
        try:
            fds = list((proc / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if not target.startswith("/dev/dri/renderD"):
                continue
            ent = out.setdefault(proc.name, {"pid": int(proc.name), "nodes": set(), "vram_bytes": 0})
            try:
                ent["comm"] = (proc / "comm").read_text().strip()
            except OSError:
                ent["comm"] = "?"
            ent["nodes"].add(target)
            v = _fdinfo_vram_bytes(proc / "fdinfo" / fd.name)
            if v:
                ent["vram_bytes"] = max(ent["vram_bytes"], v)
    return [dict(e, nodes=sorted(e["nodes"])) for e in sorted(out.values(), key=lambda e: e["pid"])]


BUSY_VRAM_BYTES = 256 << 20   # a loaded model holds GiBs; a desktop compositor holds a few MiB


def gpu_memory_at_start(cards: list[int]) -> dict[int, float]:
    """Device-wide used VRAM in MiB, including jobs that /proc permissions hide."""
    memory = {}
    for card in cards:
        r = _run_log_cmd(["xpu-smi", "stats", "-d", str(card), "-j"])
        if r is None or r.returncode != 0:
            raise ValueError(f"xpu-smi could not read VRAM usage for card {card}")
        try:
            stats = json.loads(r.stdout)
            dev_id = stats.get("device_id", stats.get("device_index"))
            if dev_id != card:
                raise ValueError("unexpected device ID")
            if "device_level" in stats:
                used = next(row["value"] for row in stats["device_level"]
                            if row["metrics_type"] == "XPUM_STATS_MEMORY_USED")
            elif isinstance(stats.get("memory"), dict) and isinstance(stats["memory"].get("used_mib"), dict):
                tiles = stats["memory"]["used_mib"]
                if not tiles:
                    raise ValueError("empty memory.used_mib")
                used = sum(float(t["current"]) for t in tiles.values())
            else:
                raise ValueError("missing memory usage field")
            if type(used) not in (float, int) or not 0 <= used < float("inf"):
                raise ValueError("invalid memory usage")
        except (KeyError, TypeError, ValueError, StopIteration) as exc:
            raise ValueError(f"card {card}: xpu-smi did not report usable VRAM usage") from exc
        memory[card] = used
    return memory


# --------------------------------------------------------------------------- commands

def resolve(path: str, models_root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else models_root / p


def lane_model(lane: Lane, args) -> Path:
    if lane.key == "qwen4-bf16-4x" and args.bf16_model:
        return Path(args.bf16_model)
    return resolve(lane.model, args.models_root)


def missing_files(lane: Lane, args) -> list[Path]:
    model = lane_model(lane, args)
    missing = [] if model.is_file() or model.is_dir() else [model]
    required = (resolve(r, args.models_root) for r in lane.require)
    return missing + [p for p in required if not p.is_file()]


def cards_csv(lane: Lane, card_pool: list[int]) -> str:
    return ",".join(str(c) for c in card_pool[:lane.cards])


def build_command(lane: Lane, mode: str, prompt: str, args) -> list[str]:
    models = str(args.models_root)
    # Path strips a leading "./". Keep the filesystem-selected binary, not a PATH lookup.
    cmd = ["timeout", "--signal=INT", "--kill-after=30", str(args.timeout), str(args.bin.absolute()),
           "--model", str(lane_model(lane, args)),
           "--cards", cards_csv(lane, args.card_pool),
           "--ctx", str(args.ctx), "--gen", str(args.gen),
           "--temp", "0", "--mode", mode]
    cmd += [a.replace("{models}", models) for a in lane.extra]
    cmd += shlex.split(args.extra_args) if args.extra_args else []
    cmd += ["--chat", prompt]
    return cmd


def select_lanes(spec: str | None) -> list[Lane]:
    """Lanes for a --lanes value. Raises ValueError for unknown ids or an empty selection (e.g. ',')."""
    if spec is None or spec.strip() == "all":
        return list(LANES)
    want = [s.strip() for s in spec.split(",") if s.strip()]
    if not want:
        raise ValueError(f"--lanes {spec!r} selects no lane; see --list-lanes")
    by_key = {ln.key: ln for ln in LANES}
    unknown = [w for w in want if w not in by_key and w not in ("qwen4", "stack")]
    if unknown:
        raise ValueError(f"unknown lane(s) {unknown}; see --list-lanes")
    out: list[Lane] = []
    for w in want:
        group = ([ln for ln in LANES if ln.section == SECTION_QWEN4] if w == "qwen4" else
                 [ln for ln in LANES if ln.section == SECTION_STACK] if w == "stack" else [by_key[w]])
        out += [ln for ln in group if ln not in out]
    return out


def lane_modes(lane: Lane, modes_filter: list[str] | None) -> list[str]:
    return [m for m in lane.modes if not modes_filter or m in modes_filter]


# --------------------------------------------------------------------------- receipts

def prompts_sha256() -> str:
    return hashlib.sha256(json.dumps(PROMPTS, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_chart_spec(lanes: list[Lane], results: dict[tuple[str, str], dict], meta: dict) -> dict:
    """Shape a renderer-compatible spec. results[(lane_key, mode)] -> receipt dict with 'mean_tps'."""
    sections = []
    for title in SECTION_ORDER:
        rows = []
        for lane in (ln for ln in lanes if ln.section == title):
            values = {}
            for mode in lane.modes:
                r = results.get((lane.key, mode))
                if r is None or r.get("mean_tps") is None:
                    values[mode] = None
                else:
                    values[mode] = {"tps": round(r["mean_tps"], 2), "receipt": r["run_id"]}
            rows.append({"label": lane.label, "values": values})
        if rows:
            sections.append({"title": title, "rows": rows})
    gen, ctx = meta.get("gen"), meta.get("ctx")
    faults_txt = ("unknown (kernel log lost)" if meta.get("kernel_log_lost")
                  else meta.get("total_new_gpu_faults"))
    busy_txt = " Cards were NOT idle (--allow-busy-gpus)." if meta.get("busy_gpus_allowed") else ""
    return {
        "title": "Intel Arc Pro B70",
        "subtitle": "Arcane v2.0 · Universal Xe2 Engine · Single-user decode (tok/s)",
        "footnote": (f"Arcane v2.0 sweep {meta.get('sweep_id', '')}: mean decode tok/s over 3 fixed prompts "
                     f"(code, math, prose), gen={gen}, ctx={ctx}, temp=0, cold process per prompt. "
                     f"Lossless = bit-exact, FP16 KV. Balanced is lossy: KV8 (Q8_0 KV) for Qwen4, "
                     f"Qwen3.8, Gemma-4 and Bonsai; Inkling-2-Mini & DeepSeek-V4.1 Balanced keep FP16 KV "
                     f"(partial TP sums / XMX DPAS). Speed is lossy. "
                     f"New GPU faults: {faults_txt}.{busy_txt}"),
        "series": [
            {"key": "lossless", "label": "Lossless (FP16 KV)", "color": "#1f77b4"},
            {"key": "balanced", "label": "Balanced (KV8; Inkling FP16 KV)", "color": "#ff7f0e"},
            {"key": "speed", "label": "Speed", "color": "#2ca02c"},
        ],
        "sections": sections,
    }


def summarize_runs(per_prompt: list[dict]) -> float | None:
    """Mean of per-prompt decode tok/s; None unless every prompt produced a clean number."""
    if not per_prompt or any(p.get("status") != "ok" or p.get("decode_tps") is None for p in per_prompt):
        return None
    return statistics.fmean(float(p["decode_tps"]) for p in per_prompt)


# --------------------------------------------------------------------------- main

def _git_rev() -> str:
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short=10", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _sha256_file(p: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help=f"arcane binary (default {DEFAULT_BIN})")
    ap.add_argument("--models-root", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--bf16-model", default=None, help="path to a full-BF16 Qwen4-35B-A3B checkpoint (4x lane)")
    ap.add_argument("--out-json", type=Path, default=None, help="receipts JSON (renderer input)")
    ap.add_argument("--out-chart", type=Path, default=None, help="render this PNG after the sweep")
    ap.add_argument("--log-dir", type=Path, default=None, help="raw per-run stdout/stderr (default next to --out-json)")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--timeout", type=int, default=180, help="seconds per engine run (timeout(1))")
    ap.add_argument("--lanes", default="all", help="comma list of lane ids, or 'qwen4' / 'stack' / 'all'")
    ap.add_argument("--modes", default=None, help="comma subset of lossless,balanced,speed")
    ap.add_argument("--cards", default="0,1,2,3", help="card pool; an N-card lane uses the first N")
    ap.add_argument("--extra-args", default="",
                    help="extra arguments appended to every engine run; lane-owned flags "
                         "(--kv, --mode, --spec, --dflash, --draft, --cards, --model, ...) are rejected")
    ap.add_argument("--allow-busy-gpus", action="store_true",
                    help="allow a diagnostic sweep when the idle-card preflight finds >= 256 MiB "
                         "of VRAM used (recorded in the receipt and the footnote)")
    ap.add_argument("--poll-s", type=float, default=2.0, help="kernel-log poll interval while an engine runs")
    ap.add_argument("--dry-run", action="store_true", help="print commands and path checks; run nothing")
    ap.add_argument("--list-lanes", action="store_true")
    args = ap.parse_args(argv)
    try:
        args.card_pool = [int(c) for c in args.cards.split(",") if c.strip() != ""]
    except ValueError:
        ap.error(f"--cards must be a comma list of integers, got {args.cards!r}")
    if not args.card_pool or len(set(args.card_pool)) != len(args.card_pool):
        ap.error("--cards must list distinct cards")
    modes_arg: str = args.modes or ""
    args.modes_filter = [m.strip() for m in modes_arg.split(",")] if modes_arg else None
    if args.modes_filter and set(args.modes_filter) - set(SERIES_KEYS):
        ap.error(f"--modes must be a subset of {','.join(SERIES_KEYS)}")
    for name in ("gen", "ctx", "timeout", "poll_s"):
        if getattr(args, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be > 0")
    bad = check_extra_args(args.extra_args)
    if bad:
        ap.error(f"--extra-args may not set lane-owned flags {bad}: they would change the mode, KV, draft, "
                 f"topology or weights behind the row label")
    if not args.list_lanes:
        try:
            args.selected_lanes = select_lanes(args.lanes)
        except ValueError as e:
            ap.error(str(e))
    return args


TIMEOUT_RCS = (124, 137, -9)   # timeout(1) expiry, 128+SIGKILL, and SIGKILL seen by Python after --kill-after


def classify_run(rc: int | None, faults: list[str], log_lost: str | None, parsed: dict,
                 meta_problems: list[str], gen: int) -> str:
    """One prompt run's status. Only "ok" produces a number."""
    if faults:
        return "fault"
    if log_lost:
        return "log-lost"
    if rc in TIMEOUT_RCS:
        return "timeout"
    if rc != 0:
        return "error"
    if parsed["decode_tps"] is None:
        return "no-decode-line"
    if meta_problems:
        return "metadata-mismatch"
    min_tokens = int(gen * 0.75) if gen >= 128 else gen
    if parsed["decode_tokens"] is not None and parsed["decode_tokens"] < min_tokens:
        return "short"
    return "ok"


STOP_STATUSES = {"fault": "GPU fault", "log-lost": "kernel log unreadable", "timeout": "engine timeout"}


def run_engine(cmd: list[str], log_path: Path, watch: FaultWatch, poll_s: float
               ) -> tuple[int | None, str, str, float, list[str], str | None]:
    """Run one engine process while following the kernel log.

    On the first fault line (or loss of the kernel log) the engine gets SIGINT, which
    timeout(1) forwards: a graceful stop, never a hard kill. Returns
    (rc, stdout, stderr, wall_s, fault_lines, log_lost_reason).
    """
    out_p, err_p = log_path.with_suffix(".stdout.tmp"), log_path.with_suffix(".stderr.tmp")
    # Catch a delayed fault from the preceding process or the idle-card probe
    # before submitting any more work.
    try:
        faults = watch.delta()
    except KernelLogLost as exc:
        return None, "", "engine not started", 0.0, [], str(exc)
    if faults:
        return None, "", "engine not started", 0.0, faults, None
    lost: str | None = None
    t0 = time.monotonic()
    with open(out_p, "w", encoding="utf-8") as fo, open(err_p, "w", encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True)
        interrupted = False
        while True:
            try:
                rc = proc.wait(timeout=poll_s)
                break
            except subprocess.TimeoutExpired:
                pass
            if lost is None:
                try:
                    faults += watch.delta()
                except KernelLogLost as e:
                    lost = str(e)
            if (faults or lost) and not interrupted:
                proc.send_signal(signal.SIGINT)
                interrupted = True
    wall = time.monotonic() - t0
    if lost is None:   # lines written while the engine was exiting
        try:
            faults += watch.delta()
        except KernelLogLost as e:
            lost = str(e)
    stdout, stderr = out_p.read_text(encoding="utf-8"), err_p.read_text(encoding="utf-8")
    out_p.unlink(missing_ok=True)
    err_p.unlink(missing_ok=True)
    return rc, stdout, stderr, wall, faults, lost


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_lanes:
        for ln in LANES:
            print(f"{ln.key:18s} {ln.cards}x  modes={','.join(ln.modes):24s} {ln.label}")
        return 0
    lanes = args.selected_lanes

    plan: list[tuple[Lane, str]] = []
    skipped: list[dict] = []
    preflight_errors: list[str] = []
    print(f"# Arcane v1.6 chart sweep  bin={args.bin}  gen={args.gen} ctx={args.ctx} temp=0 timeout={args.timeout}s")
    print(f"# prompts sha256={prompts_sha256()}  classes={','.join(PROMPTS)}")
    bin_ok = args.bin.is_file() and os.access(args.bin, os.X_OK)
    libs_missing = missing_libraries(args.bin) if bin_ok else []
    binary_status = "MISSING" if not bin_ok else "ERROR  " if libs_missing else "OK     "
    print(f"{binary_status} binary {args.bin}")
    for problem in libs_missing:
        print(f"ERROR   binary dependency check: {problem}")
    for lane in lanes:
        modes = lane_modes(lane, args.modes_filter)
        if not modes:
            print(f"SKIPPED {lane.key}: no requested mode applies (lane modes {','.join(lane.modes)})")
            continue
        if lane.cards > len(args.card_pool):
            print(f"SKIPPED {lane.key}: needs {lane.cards} cards, --cards gives {len(args.card_pool)}")
            skipped.append({"lane": lane.key, "reason": "not enough cards in --cards"})
            continue
        miss = missing_files(lane, args)
        if miss:
            print(f"SKIPPED {lane.key}: model files not on disk: {', '.join(str(m) for m in miss)}"
                  + (f" ({lane.note})" if lane.note else ""))
            skipped.append({"lane": lane.key, "reason": "missing files", "missing": [str(m) for m in miss]})
            continue
        fmt_problems = check_weight_format(lane, lane_model(lane, args))
        if fmt_problems:
            # A checkpoint that is not what the row label says is a configuration error, not a skip.
            msg = f"{lane.key}: {lane_model(lane, args)} is not a {lane.weight_format} checkpoint: " + "; ".join(fmt_problems)
            print(f"ERROR   {msg}")
            preflight_errors.append(msg)
            continue
        print(f"OK      {lane.key}: {lane_model(lane, args)}  cards={cards_csv(lane, args.card_pool)}")
        for mode in modes:
            plan.append((lane, mode))

    n_runs = len(plan) * len(PROMPTS)
    print(f"# {len(plan)} lane-modes x {len(PROMPTS)} prompts = {n_runs} runs; worst case "
          f"{n_runs * (args.timeout + 30) / 60:.0f} min")
    if args.dry_run:
        for lane, mode in plan:
            for cls, prompt in PROMPTS.items():
                print(f"[{lane.key}/{mode}/{cls}] " + shlex.join(build_command(lane, mode, prompt, args)))
        if preflight_errors:
            print(f"DRY-RUN: nothing executed; {len(preflight_errors)} preflight error(s)")
            return 2
        print("DRY-RUN: nothing executed; device idle check runs before a real sweep"
              + ("; binary preflight failed" if not bin_ok or libs_missing else ""))
        return 0

    if preflight_errors:
        print(f"error: {len(preflight_errors)} preflight error(s); fix them before a real sweep", file=sys.stderr)
        return 2
    if not bin_ok:
        print(f"error: {args.bin} is not an executable file", file=sys.stderr)
        return 2
    if libs_missing:
        print(f"error: {args.bin} cannot load {', '.join(libs_missing)}", file=sys.stderr)
        return 2
    if not plan:
        print("error: no runnable lane-modes; see the skip reasons above", file=sys.stderr)
        return 2
    if not args.out_json:
        print("error: --out-json is required for a real sweep", file=sys.stderr)
        return 2
    if shutil.which("timeout") is None:
        print("error: timeout(1) not found", file=sys.stderr)
        return 2

    try:
        watch = FaultWatch()
    except KernelLogLost as e:
        print(f"error: {e}; the fault check would be blind", file=sys.stderr)
        return 2
    print(f"# kernel log source: {watch.source}")
    cards = sorted({c for lane, _ in plan for c in args.card_pool[:lane.cards]})
    try:
        memory = gpu_memory_at_start(cards)
    except ValueError as exc:
        print(f"error: idle-card preflight failed: {exc}", file=sys.stderr)
        return 2
    holders = gpu_render_holders()
    busy = any(mib * 2**20 >= BUSY_VRAM_BYTES for mib in memory.values()) or any(
        h["vram_bytes"] >= BUSY_VRAM_BYTES for h in holders)
    for card, mib in memory.items():
        print(f"GPU     card={card} device-wide used VRAM={mib:.1f} MiB")
    for h in holders:
        print(f"GPU     holder pid={h['pid']} comm={h['comm']} vram={h['vram_bytes'] / 2**20:.0f} MiB "
              f"nodes={','.join(h['nodes'])}")
    if busy and not args.allow_busy_gpus:
        print("error: idle-card preflight found >= 256 MiB used; pass --allow-busy-gpus for a diagnostic sweep",
              file=sys.stderr)
        return 2

    sweep_id = "arcane-v16-sweep-" + dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    log_dir = args.log_dir or args.out_json.with_suffix("").parent / f"{args.out_json.stem}-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results: dict[tuple[str, str], dict] = {}
    receipts: list[dict] = []
    aborted = None
    log_lost = None
    for lane, mode in plan:
        if aborted:
            print(f"SKIPPED {lane.key}/{mode}: sweep aborted ({aborted})")
            receipts.append({"lane": lane.key, "mode": mode, "status": "skipped", "reason": aborted})
            continue
        run_id = f"{sweep_id}/{lane.key}/{mode}"
        per_prompt = []
        for cls, prompt in PROMPTS.items():
            cmd = build_command(lane, mode, prompt, args)
            log_path = log_dir / f"{lane.key}-{mode}-{cls}.log"
            print(f"RUN     [{lane.key}/{mode}/{cls}] {shlex.join(cmd)}", flush=True)
            rc, stdout, stderr, wall, faults, lost = run_engine(cmd, log_path, watch, args.poll_s)
            log_path.write_text(f"$ {shlex.join(cmd)}\n# rc={rc} wall_s={wall:.1f}\n"
                                f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n", encoding="utf-8")
            parsed = parse_engine_output(stdout)
            meta_problems = validate_decode(lane, mode, parsed["decode_tail"]) if parsed["decode_tps"] is not None else []
            status = classify_run(rc, faults, lost, parsed, meta_problems, args.gen)
            rec = {"class": cls, "status": status, "rc": rc, "wall_s": round(wall, 1),
                   "new_gpu_faults": faults, "kernel_log_lost": lost, "metadata_problems": meta_problems,
                   "log": str(log_path), **parsed}
            per_prompt.append(rec)
            tps = parsed["decode_tps"]
            print(f"{'DONE   ' if status == 'ok' else 'FAIL   '} [{lane.key}/{mode}/{cls}] status={status} "
                  f"decode={tps if tps is not None else '-'} tok/s prefill={parsed['prefill_tps'] or '-'} "
                  f"faults={len(faults)}", flush=True)
            for prob in meta_problems:
                print(f"  METADATA {prob}")
            if lost:
                log_lost = lost
                print(f"  KERNEL-LOG-LOST {lost}")
            for ln in faults:
                print(f"  FAULT {ln}")
            if status in STOP_STATUSES:
                # AGENTS.md: on the first fault / timed-out job stop new launches and keep the evidence.
                aborted = f"{STOP_STATUSES[status]} during {lane.key}/{mode}/{cls}"
                break
            if status == "metadata-mismatch":
                break   # every prompt of this lane-mode would repeat it; the lane-mode has no number
        mean = summarize_runs(per_prompt) if len(per_prompt) == len(PROMPTS) else None
        rec = {"run_id": run_id, "lane": lane.key, "label": lane.label, "section": lane.section,
               "mode": mode, "cards": cards_csv(lane, args.card_pool), "model": str(lane_model(lane, args)),
               "expected": {"mode": mode, "kv": lane.expected_kv(mode), "tp": lane.cards,
                            "spec": f"{lane.spec_kind}={lane.spec_depth}" if lane.spec_kind else "mtp=0"},
               "mean_tps": mean, "status": "ok" if mean is not None else "failed", "prompts": per_prompt}
        results[(lane.key, mode)] = rec
        receipts.append(rec)
        print(f"MEAN    [{lane.key}/{mode}] {f'{mean:.2f} tok/s' if mean is not None else 'no clean value'}")

    meta = {
        "sweep_id": sweep_id, "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": os.uname().nodename, "git_rev": _git_rev(), "bin": str(args.bin),
        "bin_realpath": str(args.bin.resolve()), "bin_sha256": _sha256_file(args.bin.resolve()),
        "gen": args.gen, "ctx": args.ctx, "temp": 0, "timeout_s": args.timeout,
        "extra_args": args.extra_args,
        "prompts": PROMPTS, "prompts_sha256": prompts_sha256(), "kernel_log_source": watch.source,
        "kernel_log_lost": log_lost,
        "total_new_gpu_faults": watch.total_new if log_lost is None else None,
        "gpu_holders_at_start": holders, "device_used_vram_mib_at_start": memory,
        "busy_gpus_allowed": busy and args.allow_busy_gpus,
        "aborted": aborted, "skipped_lanes": skipped,
    }
    spec = build_chart_spec(lanes, results, meta)
    spec["sweep"] = meta          # ignored by the renderer; kept for provenance
    spec["receipts"] = receipts
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out_json}")
    if log_lost:
        print(f"TOTAL_NEW_GPU_FAULTS=UNKNOWN (kernel log lost: {log_lost})")
    else:
        print(f"TOTAL_NEW_GPU_FAULTS={watch.total_new}")

    failed = [r["run_id"] for r in receipts if r.get("status") == "failed"]
    if failed:
        print(f"FAILED_LANE_MODES={len(failed)}: {', '.join(failed)}")
    rc = 0 if watch.total_new == 0 and not log_lost and not aborted and not failed else 1
    if args.out_chart:
        r = subprocess.run([sys.executable, str(RENDERER), "--input", str(args.out_json),
                            "--output", str(args.out_chart)])
        rc = rc or r.returncode
    return rc


if __name__ == "__main__":
    sys.exit(main())
