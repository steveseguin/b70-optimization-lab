#!/usr/bin/env python3
"""Track 3 — #723 Gate 1+2: NemoChonk fixed-residency economics and pure-CPU GGUF readout oracle audit.

Modes:
  Live Gate 1 + Gate 2 (Card 0 GPU work; never run by --self-test):
    python3 -B arcane/tests/bench_nemochonk_723_gate1.py --out-dir /tmp/wave723_live
  Gate 2 GGUF metadata audit only (pure CPU: header/KV/tensor-info only, no GPU, no journalctl, no tensor payload reads):
    python3 -B arcane/tests/bench_nemochonk_723_gate1.py --metadata-only
  CPU-only self-test (zero GPU, zero journalctl, zero real model files):
    python3 -B arcane/tests/bench_nemochonk_723_gate1.py --self-test

Engine conventions verified against repo sources:
  * Plain target-only (`--spec 0` semantics) cannot pass `--spec 0` on the CLI: b70_engine rejects `--spec` without
    `--draft` for NemoChonk (`nemochonk --spec needs --draft`). Plain is run with NO `--draft` and NO `--spec` (`mtp=0`).
  * MTP runs pass `--draft <mtp.gguf> --spec {1,3}` with `B70_NEMOCHONK_PREWARM=ram`, `B70_NEMOCHONK_RAM_INTEGRITY=1`,
    `--kv f16`, `--mode lossless`, `--card 0`.
  * Stderr banners matched: `[nemochonk] expert cache: <MiB> MiB, <pct>% of the experts, advise=<n> prewarm=<m>` (and the
    older `<MiB> MiB, advise=<n> prewarm=<m>` form), summary `[nemochonk] expert cache: slots=... hit_rate=...%
    pcie_h2d_MiB=...`, `[nemochonk] ram_integrity: ... ok=1`, and engine VRAM allocation lines (`VRAM=<x> GiB` on Loaded,
    `<g> GiB on the card` on card banner). DECODE stdout line reuses `nc10.parse_decode` for MTP and a strict plain branch.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import bench_wave_p0_cancel_live as p0  # noqa: E402  (FaultJournal, collect_fault_tally, reap_bounded, count_fault_lines)
import bench_nemochonk_nc10_abba as nc10  # noqa: E402  (PROMPTS, parse_decode, banner constants/conventions)

ARCANE_DIR = TESTS_DIR.parent
REPO_ROOT = ARCANE_DIR.parent
DEFAULT_BINARY = "arcane/build/b70_engine"
DEFAULT_MODEL = ("/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
                 "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
DEFAULT_DRAFT = ("/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
                 "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf")
DEFAULT_OUT_DIR = "/tmp/wave723_live"
DEFAULT_CARD, DEFAULT_CTX, DEFAULT_KV = 0, 4096, "f16"
DEFAULT_CARVE_MIB = "1280,2048"
DEFAULT_GEN_TOKENS = 64
DEFAULT_PROMPTS = "long_p1024,golden_france"
SCHEMA = "nemochonk-723-gate1-gate2-v1"

TLWU_MODEL = "tlwu/NemoChonk-Nano-95B-A7B-DFlash2"
TLWU_NUM_TARGET_LAYERS = 72
TLWU_TAP_MODE = "readout"
TLWU_TAP_LAYER_IDS = [5, 21, 39, 57, 72]

# Gate 1 economics constants (from #723 admission bar and H200 pooled-ceiling reference).
CARD_VRAM_TOTAL_MIB = 32656.0            # 31.89 GiB B70 device memory budget
DRAFTER_BF16_TAPS_MIB = 1040.0           # #723 ticket budget constant (kept at 1040.0). WARNING: 560M BF16 weights ALONE
                                         # are ~1068 MiB (560e6 * 2 / 2**20 = 1068.1 MiB) BEFORE taps/ring/scratch, so a real
                                         # BF16 drafter+taps footprint exceeds ~1068 MiB. Live headroom 2560.64 MiB (2.50 GiB)
                                         # clears both 1040 MiB and ~1068+ MiB, leaving ~+1.4 GiB over the weights alone.
H200_GREEDY_TOK_S_BASE, H200_GREEDY_TOK_S_POOLED = 2.585, 3.481
H200_SAMPLED_TOK_S_BASE, H200_SAMPLED_TOK_S_POOLED = 2.430, 3.094
ADMISSION_NET_SPEEDUP_MIN = 1.05         # strictly > 5% admission bar
# Stated total-step-time ceilings for the >5% bar: exact <(3.481/2.585)/1.05 greedy and <1.212x sampled.
MAX_TOTAL_STEP_TIME_RATIO_GREEDY = (H200_GREEDY_TOK_S_POOLED / H200_GREEDY_TOK_S_BASE) / ADMISSION_NET_SPEEDUP_MIN
MAX_TOTAL_STEP_TIME_RATIO_SAMPLED = 1.212

TAU_CONT_ENV, TAU_VERIFY_ENV = "B70_NEMOCHONK_MTP_TAU_CONT", "B70_NEMOCHONK_MTP_TAU_VERIFY"
VRAM_EXPERTS_ENV = "B70_NEMOCHONK_VRAM_EXPERTS_MIB"

RE_BLOCK_NAME = re.compile(r"^blk\.(\d+)(?:\.|$)")
RE_EXPERT_CACHE_MIB = re.compile(
    r"^\[nemochonk\][ \t]+expert cache:[ \t]+([0-9]+(?:\.[0-9]+)?)[ \t]+MiB,[ \t]*"
    r"(?:([0-9]+(?:\.[0-9]+)?)%[ \t]+of[ \t]+the[ \t]+experts,[ \t]*)?advise=(\d+)[ \t]+prewarm=(\S+)\s*$",
    re.M,
)
RE_CARD_BANNER = re.compile(r"^\[nemochonk\][ \t]+card[ \t]+(\d+):[^\n]*$", re.M)
RE_RAM_LINE = re.compile(r"^\[nemochonk\][ \t]+ram_integrity:[^\n]*$", re.M)
RE_SUMMARY_LINE = re.compile(r"^\[nemochonk\][ \t]+expert cache:[^\n]*hit_rate=[^\n]*$", re.M)
RE_LOADED_VRAM = re.compile(r"\bVRAM[ \t]*=[ \t]*([0-9]+(?:\.[0-9]+)?)[ \t]*(GiB|MiB|GB|MB)\b", re.I)
RE_VRAM_USED_FIELD = re.compile(
    r"\b(?:peak_)?vram(?:_used)?[ \t]*[=:][ \t]*([0-9]+(?:\.[0-9]+)?)[ \t]*(GiB|MiB|GB|MB)\b", re.I
)
RE_VRAM_BYTES = re.compile(r"\bvram(?:_used)?_bytes[ \t]*[=:][ \t]*(\d+)\b", re.I)
RE_CARD_ALLOC_GIB = re.compile(r"^\[nemochonk\][ \t]+card[ \t]+\d+:[ \t]+([0-9]+(?:\.[0-9]+)?)[ \t]+GiB on the card\b", re.M)
RE_MTP_CARD_MIB = re.compile(r"^\[nemochonk\] mtp=\d+[^\n]*:[ \t]+([0-9]+(?:\.[0-9]+)?) MiB on the card", re.M)
RE_TOKENS_LINE = re.compile(r"^TOKENS[ \t]+([0-9]+(?:,[0-9]+)*)[ \t]*$", re.M)
RE_TOKENS_RAW = re.compile(r"^TOKENS\b[^\n]*$", re.M)
RE_TEXT_START = re.compile(r"^TEXT[ \t]", re.M)
RE_STEPS_FIELD = re.compile(r"(?:^|[\s,\[])steps=(\d+)(?=[\s,\]]|$)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def resolve_binary(path_arg: str | Path) -> Path:
    p = Path(path_arg)
    if p.is_file():
        return p.resolve()
    rp = REPO_ROOT / p
    if rp.is_file():
        return rp.resolve()
    return p


# ==================================================================================================
# Gate 2: pure-CPU GGUF metadata + tensor-info audit (stdlib struct only, never reads tensor payloads)
# ==================================================================================================
GGUF_FIXED_TYPE_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
MAX_GGUF_STRING_BYTES = 1 << 26       # 64 MiB cap per metadata string against corrupt headers
MAX_GGUF_ARRAY_ITEMS = 10_000_000     # 10M items per array (tokenizer vocabularies fit comfortably)
MAX_GGUF_METADATA_BYTES = 256 << 20   # 256 MiB aggregate cap on KV metadata bytes consumed


class _GGUFCursor:
    """Bounds-checked reader on an unbuffered stream; tracks physical read end vs payload start and KV byte budget."""

    def __init__(self, fh: Any, file_size: int):
        self.fh = fh
        self.file_size = file_size
        self.pos = int(fh.tell())
        self.max_read_end = self.pos
        self.max_physical_read_end = self.pos
        self.bytes_read = 0
        self.meta_base = 0
        self.meta_byte_cap: int | None = None

    def tell(self) -> int:
        return self.pos

    def _check_meta_cap(self, end_pos: int) -> None:
        if self.meta_byte_cap is not None and end_pos - self.meta_base > self.meta_byte_cap:
            raise ValueError(
                f"GGUF aggregate metadata byte cap exceeded ({end_pos - self.meta_base} > {self.meta_byte_cap} bytes)"
            )

    def read_exact(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.file_size:
            raise ValueError(f"GGUF truncated/out-of-bounds read at {self.pos} of {n} bytes (file size {self.file_size})")
        self._check_meta_cap(self.pos + n)
        start_pos = self.pos
        data = self.fh.read(n)
        if len(data) != n:
            raise ValueError(f"GGUF short read at {start_pos}: wanted {n}, got {len(data)}")
        end_pos = int(self.fh.tell())
        if end_pos != start_pos + n:
            raise ValueError(f"GGUF physical read position {end_pos} != expected {start_pos + n} (requires buffering=0)")
        self.pos = end_pos
        self.max_read_end = max(self.max_read_end, end_pos)
        self.max_physical_read_end = max(self.max_physical_read_end, end_pos)
        self.bytes_read += len(data)
        return data

    def skip_exact(self, n: int) -> None:
        if n < 0 or self.pos + n > self.file_size:
            raise ValueError(f"GGUF skip out of bounds at {self.pos} of {n} bytes (file size {self.file_size})")
        self._check_meta_cap(self.pos + n)
        self.fh.seek(n, os.SEEK_CUR)
        self.pos = int(self.fh.tell())

    def u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read_exact(8))[0]

    def string(self, *, read_bytes: bool = True) -> str | None:
        n = self.u64()
        if n > MAX_GGUF_STRING_BYTES:
            raise ValueError(f"GGUF string length {n} exceeds cap {MAX_GGUF_STRING_BYTES}")
        if not read_bytes:
            self.skip_exact(n)
            return None
        return self.read_exact(n).decode("utf-8", errors="replace")

    def value(self, vtype: int) -> Any:
        if vtype in GGUF_FIXED_TYPE_FMT:
            fmt, size = GGUF_FIXED_TYPE_FMT[vtype]
            return struct.unpack(fmt, self.read_exact(size))[0]
        if vtype == GGUF_TYPE_STRING:
            return self.string(read_bytes=True)
        if vtype == GGUF_TYPE_ARRAY:
            self.skip_array()
            return None
        raise ValueError(f"unknown GGUF metadata value type {vtype}")

    def skip_value(self, vtype: int) -> None:
        """Skip a KV value (including strings) via seek without decoding or retaining it."""
        if vtype in GGUF_FIXED_TYPE_FMT:
            self.skip_exact(GGUF_FIXED_TYPE_FMT[vtype][1])
        elif vtype == GGUF_TYPE_STRING:
            n = self.u64()
            if n > MAX_GGUF_STRING_BYTES:
                raise ValueError(f"GGUF string length {n} exceeds cap {MAX_GGUF_STRING_BYTES}")
            self.skip_exact(n)
        elif vtype == GGUF_TYPE_ARRAY:
            self.skip_array()
        else:
            raise ValueError(f"unknown GGUF metadata value type {vtype}")

    def skip_array(self) -> tuple[int, int]:
        elem_type = self.u32()
        count = self.u64()
        if count > MAX_GGUF_ARRAY_ITEMS:
            raise ValueError(f"GGUF array item count {count} exceeds cap {MAX_GGUF_ARRAY_ITEMS}")
        if elem_type in GGUF_FIXED_TYPE_FMT:
            self.skip_exact(elem_type_size(elem_type) * count)
        elif elem_type == GGUF_TYPE_STRING:
            for _ in range(count):
                self.string(read_bytes=False)
        else:
            raise ValueError(f"unsupported/nested GGUF array element type {elem_type}")
        return elem_type, count


def elem_type_size(t: int) -> int:
    if t not in GGUF_FIXED_TYPE_FMT:
        raise ValueError(f"GGUF type {t} has no fixed scalar size")
    return GGUF_FIXED_TYPE_FMT[t][1]


def derive_shard2_path(model_path: Path) -> Path | None:
    """Derive sibling shard 2 path from `-00001-of-00002.gguf` naming (None if not sharded)."""
    m = re.search(r"-(\d+)-of-(\d+)\.gguf$", model_path.name)
    if not m:
        return None
    cur_s, total_s = m.group(1), m.group(2)
    width = len(cur_s)
    nxt = int(cur_s) + 1
    if nxt > int(total_s):
        return None
    new_name = model_path.name[: m.start()] + f"-{nxt:0{width}d}-of-{int(total_s):0{len(total_s)}d}.gguf"
    return model_path.with_name(new_name)


def audit_gguf_metadata(model_path: str | Path, *, expected_block_count: int = 40) -> dict[str, Any]:
    """Read ONLY GGUF magic/version, header counts, KV metadata and tensor-info table of shard 1.

    `block_count` / `shard1_block_count` and `layer_indices` describe shard 1 ONLY. Requires unbuffered
    (`buffering=0`) reads so physical file positions reflect true kernel reads; `tensor_payload_bytes_read` is the
    overlap of actual physical read extent past `payload_start_offset` (never hardcoded). Fails closed (raises
    `ValueError`) unless `general.architecture == "nemochonk"` and integral `nemochonk.block_count == expected_block_count`
    (default 40). Shard 2 is only stat()ed for existence and size, never opened.
    """
    p = Path(model_path)
    file_size = p.stat().st_size
    with p.open("rb", buffering=0) as fh:
        cur = _GGUFCursor(fh, file_size)
        magic = cur.read_exact(4)
        if magic != b"GGUF":
            raise ValueError(f"{p}: bad GGUF magic {magic!r}")
        version = cur.u32()
        if version not in (2, 3):
            raise ValueError(f"{p}: unsupported GGUF version {version} (expected 2 or 3)")
        n_tensors = cur.u64()
        n_kv = cur.u64()
        if n_kv > 1_000_000 or n_tensors > 10_000_000 or n_tensors > max(1, file_size // 16):
            raise ValueError(f"{p}: implausible GGUF header counts n_tensors={n_tensors} n_kv={n_kv}")

        cur.meta_base = cur.tell()
        cur.meta_byte_cap = MAX_GGUF_METADATA_BYTES
        scalar_meta: dict[str, Any] = {}
        keep_scalar_keys = {"general.architecture", "general.alignment", "nemochonk.block_count"}
        array_keys_count = 0
        for _ in range(n_kv):
            key = cur.string(read_bytes=True)
            assert isinstance(key, str)
            vtype = cur.u32()
            if vtype == GGUF_TYPE_ARRAY:
                cur.skip_array()
                array_keys_count += 1
            elif key in keep_scalar_keys:
                scalar_meta[key] = cur.value(vtype)
            else:
                # Never retain/decode unneeded KV strings, large token lists or chat templates.
                cur.skip_value(vtype)

        layer_indices_set: set[int] = set()
        block_prefix_tensor_count = 0
        non_block_tensor_count = 0
        type_counts: dict[str, int] = {}
        sample_names: list[str] = []
        for _ in range(n_tensors):
            name = cur.string(read_bytes=True)
            assert isinstance(name, str)
            n_dims = cur.u32()
            if n_dims > 8:
                raise ValueError(f"GGUF tensor {name!r} has implausible n_dims={n_dims}")
            dims: list[int] = []
            for _d in range(n_dims):
                dim = cur.u64()
                if dim == 0:
                    raise ValueError(f"GGUF tensor {name!r} has zero dimension")
                dims.append(dim)
            ttype = cur.u32()
            _toff = cur.u64()   # tensor data offset is recorded in header but NEVER seeked/read
            m = RE_BLOCK_NAME.match(name)
            if m:
                layer_indices_set.add(int(m.group(1)))
                block_prefix_tensor_count += 1
            else:
                non_block_tensor_count += 1
            key_t = str(ttype)
            type_counts[key_t] = type_counts.get(key_t, 0) + 1
            if len(sample_names) < 12:
                sample_names.append(name)
        cur.meta_byte_cap = None

        tensor_info_end_offset = cur.tell()
        alignment = scalar_meta.get("general.alignment", 32)
        try:
            align_int = max(1, int(alignment))
        except (TypeError, ValueError):
            align_int = 32
        payload_start_offset = ((tensor_info_end_offset + align_int - 1) // align_int) * align_int
        # Physical file position after real (unbuffered) reads only — never logical seek end and never hardcoded.
        tensor_payload_bytes_read = max(0, cur.max_physical_read_end - payload_start_offset)
        max_physical_read_end = cur.max_physical_read_end
        header_bytes_actually_read = cur.bytes_read

    arch = scalar_meta.get("general.architecture")
    block_count_key = "nemochonk.block_count" if "nemochonk.block_count" in scalar_meta else None
    raw_block_count = scalar_meta.get("nemochonk.block_count")
    block_count: int | None = None
    if isinstance(raw_block_count, int) and not isinstance(raw_block_count, bool):
        block_count = raw_block_count
    if arch != "nemochonk":
        raise ValueError(f"{p}: general.architecture={arch!r} != 'nemochonk' (rejecting non-nemochonk GGUF)")
    if block_count is None or block_count != expected_block_count:
        raise ValueError(
            f"{p}: nemochonk.block_count={raw_block_count!r} is not integral expected {expected_block_count}"
        )

    layer_indices = sorted(layer_indices_set)
    min_layer = layer_indices[0] if layer_indices else None
    max_layer = layer_indices[-1] if layer_indices else None
    contiguous_from_zero = bool(layer_indices) and layer_indices == list(range(len(layer_indices)))

    tap_ids_in_range = [i for i in TLWU_TAP_LAYER_IDS if i in layer_indices_set]
    tap_ids_out_of_range = [i for i in TLWU_TAP_LAYER_IDS if i not in layer_indices_set]
    tlwu_mismatch = block_count != TLWU_NUM_TARGET_LAYERS or TLWU_TAP_MODE != "identity"
    mismatch_reasons: list[str] = []
    if block_count != TLWU_NUM_TARGET_LAYERS:
        mismatch_reasons.append(
            f"GGUF shard-1 block_count={block_count} vs {TLWU_MODEL} num_target_layers={TLWU_NUM_TARGET_LAYERS}"
        )
    if TLWU_TAP_MODE != "identity":
        mismatch_reasons.append(
            f"target checkpoint declares tap_mode={TLWU_TAP_MODE!r} with tap layer IDs {TLWU_TAP_LAYER_IDS}; "
            "readout taps are not physical transformer block indices"
        )
    if tlwu_mismatch and tap_ids_out_of_range:
        mismatch_reasons.append(
            f"tap IDs {tap_ids_out_of_range} do not even exist as physical blk.* indices in GGUF shard 1 "
            f"(observed layer index range {min_layer}..{max_layer})"
        )
    if tlwu_mismatch:
        mismatch_reasons.append(
            "num_target_layers/tap_mode mismatch vs physical GGUF blocks means layer IDs must NOT be mapped blindly "
            "onto GGUF blk.<n> blocks; an explicit Gate 2 readout oracle is required"
        )

    shard2 = derive_shard2_path(p)
    shard2_exists = bool(shard2 is not None and shard2.is_file())
    shard2_size = shard2.stat().st_size if shard2_exists and shard2 is not None else None

    return {
        "ok": arch == "nemochonk" and block_count is not None and block_count == expected_block_count,
        "model_shard1": str(p),
        "file_size_bytes": file_size,
        "gguf_version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "general_architecture": arch,
        "block_count": block_count,
        "shard1_block_count": block_count,
        "block_count_scope": "shard1_only",
        "block_count_key": block_count_key,
        "expected_block_count": expected_block_count,
        "block_count_matches_40": block_count == expected_block_count,
        "layer_indices": layer_indices,
        "layer_index_count": len(layer_indices),
        "layer_index_min": min_layer,
        "layer_index_max": max_layer,
        "layer_indices_contiguous_from_zero": contiguous_from_zero,
        "block_prefix_tensor_count": block_prefix_tensor_count,
        "non_block_tensor_count": non_block_tensor_count,
        "tensor_type_counts": type_counts,
        "sample_tensor_names": sample_names,
        "array_keys_count": array_keys_count,
        "metadata_byte_cap_bytes": MAX_GGUF_METADATA_BYTES,
        "block_count_array_keys_note": "arrays and unneeded KV strings skipped via seek without decoding or retaining values",
        "general_alignment": align_int,
        "tensor_info_end_offset": tensor_info_end_offset,
        "tensor_payload_start_offset": payload_start_offset,
        "tensor_payload_bytes_read": tensor_payload_bytes_read,
        "header_bytes_actually_read": header_bytes_actually_read,
        "max_physical_read_offset": max_physical_read_end,
        "unbuffered_reads": True,
        "payload_boundary_respected": tensor_payload_bytes_read == 0 and max_physical_read_end <= payload_start_offset,
        "shard2_path": str(shard2) if shard2 is not None else None,
        "shard2_exists": shard2_exists,
        "shard2_size_bytes": shard2_size,
        "tlwu_reference": {
            "checkpoint": TLWU_MODEL,
            "num_target_layers": TLWU_NUM_TARGET_LAYERS,
            "tap_mode": TLWU_TAP_MODE,
            "tap_layer_ids": list(TLWU_TAP_LAYER_IDS),
        },
        "tlwu_mismatch": tlwu_mismatch,
        "mismatch_reasons": mismatch_reasons,
        "tap_ids_present_as_physical_gguf_blocks": tap_ids_in_range,
        "tap_ids_out_of_physical_range": tap_ids_out_of_range,
        "gate2_readout_oracle_required": True,
        "gate2_readout_oracle_note": (
            "Do NOT map tlwu readout tap IDs [5,21,39,57,72] blindly onto physical GGUF blk.* indices; "
            "Gate 2 requires an explicit readout-oracle mapping before any external drafter tap hookup."
        ),
    }


# ==================================================================================================
# Gate 1: command, env and stderr/stdout parsing
# ==================================================================================================
def parse_carve_mib(text: str | Sequence[int]) -> list[int]:
    if isinstance(text, (list, tuple)):
        vals = [int(x) for x in text]
    else:
        parts = [p.strip() for p in str(text).split(",")]
        if not parts or any(p == "" for p in parts):
            raise ValueError(f"--carve-mib must be a non-empty comma-separated integer list, got {text!r}")
        try:
            vals = [int(p) for p in parts]
        except ValueError as e:
            raise ValueError(f"--carve-mib invalid integer in {text!r}") from e
    if any(v < 0 for v in vals):
        raise ValueError(f"--carve-mib entries must be >= 0, got {vals}")
    return list(dict.fromkeys(vals))


def build_gate1_env(*, vram_experts: str | int = "auto", tau_cont: str | None = None,
                    tau_verify: str | None = None, card: int = 0,
                    base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    for k in list(env):
        if k.startswith("B70_NEMOCHONK_") or k == "B70_PROF":
            env.pop(k, None)
    # PINNED_ENV from nc10 = {B70_PROF: 0, B70_NEMOCHONK_PREWARM: ram, B70_NEMOCHONK_RAM_INTEGRITY: 1, B70_NEMOCHONK_LOOKAHEAD: 0}
    env.update(nc10.PINNED_ENV)
    env["B70_NEMOCHONK_MTP_TAU_CONT"] = tau_cont if tau_cont is not None else "0"
    env["B70_NEMOCHONK_MTP_TAU_VERIFY"] = tau_verify if tau_verify is not None else "0"
    env[VRAM_EXPERTS_ENV] = str(vram_experts)
    env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{int(card)}"
    return env


def build_nemochonk_cmd(binary: Path | str, *, model: str | Path, prompt_text: str, gen: int,
                        draft: str | Path | None = None, spec: int = 0, card: int = DEFAULT_CARD,
                        ctx: int = DEFAULT_CTX, kv: str = DEFAULT_KV, mode: str = "lossless") -> list[str]:
    cmd = [str(binary), "--model", str(model), "--card", str(card), "--ctx", str(ctx), "--kv", kv,
           "--mode", mode, "--gen", str(gen), "--prompt", prompt_text]
    if draft is not None and spec > 0:
        # b70_engine rejects --spec without --draft (and --spec 0 on NemoChonk); spec>0 always has both.
        cmd += ["--draft", str(draft), "--spec", str(spec)]
    return cmd


def _strict_int_on(line: str, name: str) -> int | None:
    return nc10._strict_int(line, name, 0, 2**62)


def _tau_list_on(line: str, name: str) -> list[float] | None:
    return nc10._strict_float_list(line, name)


def _tau_matches_env(got: list[float] | None, env_str: str) -> bool:
    if got is None or len(got) != nc10.K_MAX_SPEC or not env_str:
        return False
    try:
        exp = nc10.expand_tau_list(nc10.parse_tau_float_list(env_str), nc10.K_MAX_SPEC)
    except ValueError:
        return False
    for i, g in enumerate(got):
        e = exp[i] if i < len(exp) else exp[-1]
        if abs(g - e) > 5e-4 * max(1.0, abs(e)):
            return False
    return True


def parse_nemochonk_run(stdout: str, stderr: str, *, expected_card: int = 0, expected_gen: int | None = None,
                        expected_spec: int | None = None, expected_tau_cont: str | None = None,
                        expected_tau_verify: str | None = None) -> dict[str, Any]:
    """Strict parser matching `nemochonk_graph.hpp` and `b70_engine.cpp` banners (reuses `nc10.parse_decode`)."""
    errors: list[str] = []
    card_lines = RE_CARD_BANNER.findall(stderr)
    card_matches = [ln for ln in RE_CARD_BANNER.finditer(stderr) if int(ln.group(1)) == expected_card]
    if len(card_matches) != 1:
        errors.append(f"expected exactly 1 '[nemochonk] card {expected_card}:' line, found {len(card_matches)} (all={len(card_lines)})")
    card_line = card_matches[0].group(0) if card_matches else ""

    arc_cards = [int(m.group(1)) for m in nc10.RE_ARC_CARD.finditer(stderr)]
    if any(c != expected_card for c in arc_cards):
        errors.append(f"[arcane] card lines show unexpected card indices: {arc_cards}")

    ram_integrity_banner = _strict_int_on(card_line, "ram_integrity") if card_line else None
    if card_line and ram_integrity_banner != 1:
        errors.append(f"card banner ram_integrity={ram_integrity_banner} != 1")

    ram_lines = RE_RAM_LINE.findall(stderr)
    ram_ok_vals: list[str] = []
    for ln in ram_lines:
        ram_ok_vals.extend(m.group(1) for m in nc10.RE_RAM_OK.finditer(ln))
    ram_integrity_ok = bool(ram_lines) and ram_ok_vals == ["1"]
    if not ram_integrity_ok:
        errors.append(f"ram_integrity ok=1 check failed (lines={len(ram_lines)}, ok values={ram_ok_vals})")

    cache_mib_lines = list(RE_EXPERT_CACHE_MIB.finditer(stderr))
    expert_cache_mib: float | None = None
    expert_cache_pct: float | None = None
    prewarm: str | None = None
    if len(cache_mib_lines) == 1:
        m = cache_mib_lines[0]
        expert_cache_mib = float(m.group(1))
        expert_cache_pct = float(m.group(2)) if m.group(2) is not None else None
        prewarm = m.group(4)
    else:
        errors.append(f"expected 1 expert-cache sizing line with MiB/prewarm=, found {len(cache_mib_lines)}")
    if prewarm != "ram":
        errors.append(f"prewarm={prewarm!r} != 'ram'")

    summary_lines = RE_SUMMARY_LINE.findall(stderr)
    hit_rate_pct: float | None = None
    pcie_h2d_mib: float | None = None
    cache_slots: int | None = None
    cache_hits: int | None = None
    cache_misses: int | None = None
    if summary_lines:
        sl = summary_lines[-1]
        cache_slots = _strict_int_on(sl, "slots")
        cache_hits = _strict_int_on(sl, "hits")
        cache_misses = _strict_int_on(sl, "misses")
        hm = re.findall(r"(?:^|\s)hit_rate=([0-9]+(?:\.[0-9]+)?)%?(?=\s|$)", sl)
        hit_rate_pct = float(hm[0]) if len(hm) == 1 else None
        pcie_h2d_mib = nc10._strict_float(sl, "pcie_h2d_MiB")
        if hit_rate_pct is None or not (0.0 <= hit_rate_pct <= 100.0):
            errors.append(f"summary hit_rate malformed: {hit_rate_pct}")
        if pcie_h2d_mib is None or pcie_h2d_mib < 0:
            errors.append(f"summary pcie_h2d_MiB malformed: {pcie_h2d_mib}")
    else:
        errors.append("missing '[nemochonk] expert cache: ... hit_rate= ...' summary line")

    if expected_spec is not None and card_line:
        got_mtp = _strict_int_on(card_line, "mtp")
        # Banner mtp is draft depth when drafter loaded (MTP-3 -> 3, plain -> 0).
        if got_mtp != expected_spec:
            errors.append(f"card banner mtp={got_mtp} != expected {expected_spec}")

    if expected_tau_cont is not None and card_line:
        got_tc = _tau_list_on(card_line, "mtp_tau_cont")
        if not _tau_matches_env(got_tc, expected_tau_cont):
            errors.append(f"mtp_tau_cont banner {got_tc} does not match env {expected_tau_cont}")
    if expected_tau_verify is not None and card_line:
        got_tv = _tau_list_on(card_line, "mtp_tau_verify")
        if not _tau_matches_env(got_tv, expected_tau_verify):
            errors.append(f"mtp_tau_verify banner {got_tv} does not match env {expected_tau_verify}")

    # VRAM used candidates (MiB): Loaded `VRAM=x GiB`, `vram_used=...`, card banner allocation `x GiB on the card`.
    vram_candidates: dict[str, float] = {}
    for m in RE_LOADED_VRAM.finditer(stderr):
        v = float(m.group(1)) * (1024.0 if m.group(2).lower() in ("gib", "gb") else 1.0)
        vram_candidates["loaded_vram_banner"] = max(v, vram_candidates.get("loaded_vram_banner", 0.0))
    for m in RE_VRAM_USED_FIELD.finditer(stderr):
        v = float(m.group(1)) * (1024.0 if m.group(2).lower() in ("gib", "gb") else 1.0)
        vram_candidates["vram_used_field"] = max(v, vram_candidates.get("vram_used_field", 0.0))
    for m in RE_VRAM_BYTES.finditer(stderr):
        vram_candidates["vram_used_bytes"] = max(float(int(m.group(1))) / (1024.0 * 1024.0),
                                                 vram_candidates.get("vram_used_bytes", 0.0))
    alloc_gibs = [float(m.group(1)) for m in RE_CARD_ALLOC_GIB.finditer(stderr)]
    if alloc_gibs:
        vram_candidates["card_banner_alloc_gib"] = max(alloc_gibs) * 1024.0
    mtp_card_mib_vals = [float(m.group(1)) for m in RE_MTP_CARD_MIB.finditer(stderr)]
    vram_used_mib = max(vram_candidates.values()) if vram_candidates else None

    # DECODE line on stdout before TEXT.
    tm = RE_TEXT_START.search(stdout)
    pre_text = stdout[: tm.start()] if tm else stdout
    decode_lines = list(nc10.RE_DECODE_ANY.findall(pre_text))
    dec: dict[str, Any] | None = None
    steps_source = "spec_steps"
    if len(decode_lines) != 1:
        errors.append(f"expected 1 DECODE line in pre-TEXT stdout, found {len(decode_lines)}")
    else:
        ln = decode_lines[0]
        if RE_STEPS_FIELD.search(ln):
            dec, derr = nc10.parse_decode(pre_text)
            if derr or dec is None:
                errors.extend(derr or ["parse_decode failed"])
                dec = None
            elif expected_spec is not None and expected_spec > 0 and not (
                isinstance(dec.get("steps"), int) and not isinstance(dec.get("steps"), bool) and dec["steps"] > 0
            ):
                errors.append(f"speculative DECODE steps={dec.get('steps')!r} not positive for expected_spec={expected_spec}")
                dec = None
        elif expected_spec is not None and expected_spec > 0:
            # P1 #9: never fall back to plain emitted-minus-1 formula when speculative telemetry is expected.
            errors.append(
                f"expected speculative DECODE steps= telemetry for expected_spec={expected_spec}, got non-spec "
                f"DECODE line without steps= (plain fallback forbidden): {ln[:120]}"
            )
        else:
            m = nc10.RE_DECODE.search(ln)
            if not m:
                errors.append(f"DECODE line malformed (plain): {ln[:160]}")
            else:
                n_tok, dec_ms, tok_s = int(m.group(1)), float(m.group(2)), float(m.group(3))
                if dec_ms <= 0 or n_tok < 1:
                    errors.append("plain DECODE has non-positive ms or n < 1")
                elif abs(tok_s - (max(1, n_tok - 1) * 1000.0 / dec_ms)) > 0.1 and n_tok > 1:
                    errors.append(f"plain tok/s {tok_s} disagrees with (n-1)*1000/ms {(n_tok - 1) * 1000.0 / dec_ms:.4f}")
                steps_plain = max(1, n_tok - 1)
                steps_source = "plain_emitted_minus_1"
                dec = {
                    "n": n_tok, "ms": dec_ms, "tok_s": tok_s, "ms_step": dec_ms / steps_plain,
                    "steps": steps_plain, "tok_per_step": 1.0 if n_tok > 1 else 0.0,
                    "accept_a": 0, "accept_b": 0, "accept_pct": None,
                }

    tok_raws = RE_TOKENS_RAW.findall(pre_text)
    tok_ms = RE_TOKENS_LINE.findall(pre_text)
    tokens_count: int | None = None
    tokens_sha256: str | None = None
    if len(tok_raws) == 1 and len(tok_ms) == 1:
        toks = [int(x) for x in tok_ms[0].split(",")]
        tokens_count = len(toks)
        tokens_sha256 = nc10.sha256_tokens_line(tok_raws[0])
        if dec is not None and dec["n"] != tokens_count:
            errors.append(f"TOKENS count {tokens_count} != DECODE n {dec['n']}")
    else:
        errors.append(f"expected 1 TOKENS line pre-TEXT, found raw={len(tok_raws)} parsed={len(tok_ms)}")
    if expected_gen is not None and tokens_count != expected_gen:
        errors.append(f"tokens_count={tokens_count} != expected gen={expected_gen}")

    metrics = None
    if dec is not None:
        metrics = {
            "tok_s": dec["tok_s"], "ms_step": dec["ms_step"], "decode_ms": dec["ms"],
            "steps": dec["steps"], "steps_source": steps_source, "tok_per_step": dec["tok_per_step"],
            "accept_a": dec["accept_a"], "accept_b": dec["accept_b"], "accept_pct": dec["accept_pct"],
            "hit_rate_pct": hit_rate_pct, "pcie_h2d_MiB": pcie_h2d_mib, "expert_cache_mib": expert_cache_mib,
            "vram_used_mib": vram_used_mib,
        }
    return {
        "ok": not errors and hit_rate_pct is not None and pcie_h2d_mib is not None,
        "errors": errors,
        "metrics": metrics,
        "banner": {
            "expert_cache_mib": expert_cache_mib, "expert_cache_pct": expert_cache_pct, "prewarm": prewarm,
            "card_ram_integrity": ram_integrity_banner, "ram_integrity_ok": ram_integrity_ok,
            "hit_rate_pct": hit_rate_pct, "pcie_h2d_MiB": pcie_h2d_mib, "slots": cache_slots,
            "hits": cache_hits, "misses": cache_misses, "vram_sources_mib": vram_candidates,
            "mtp_card_mib": max(mtp_card_mib_vals) if mtp_card_mib_vals else None,
        },
        "tokens_count": tokens_count,
        "tokens_sha256": tokens_sha256,
    }


# ==================================================================================================
# Gate 1: economics & breakeven math (pure)
# ==================================================================================================
def compute_carved_budget_mib(auto_expert_mib: float, carve_mib: int) -> int:
    return max(0, int(round(auto_expert_mib)) - int(carve_mib))


def compute_step_time_breakeven(*, h200_base_tok_s: float, h200_pooled_tok_s: float,
                                max_total_step_time_ratio: float, carved_ms_step: float,
                                baseline_ms_step: float) -> dict[str, float | bool]:
    """Exact Gate 1 breakeven math vs pooled H200 throughput ceiling.

    With pooled throughput gain `R = pooled_tok_s / base_tok_s`, total throughput multiplier vs original target is
    `R / S_total`, where `S_total` is total step-time ratio (carved baseline slowdown * external drafter overhead).
    Requiring a net `> 5%` (`S_net > 1.05`) speedup means `S_total < R / 1.05`:
      * `max_external_drafter_overhead_ratio = max_total_step_time_ratio / carved_step_time_ratio` is the maximum
        extra per-step time multiplier the external drafter (draft pass + taps + tree verify overhead) can add ON TOP
        of the carved target's already-inflated step time while still clearing 5%.
      * `min_external_drafter_speedup_for_5pct = 1.05 * carved_step_time_ratio` is the minimum throughput multiplier
        the external drafter itself must deliver on B70 to offset the carve.
    """
    if baseline_ms_step <= 0 or carved_ms_step <= 0:
        raise ValueError("ms_step values must be > 0")
    r_exact = h200_pooled_tok_s / h200_base_tok_s
    carved_ratio = carved_ms_step / baseline_ms_step
    max_drafter_overhead_ratio = max_total_step_time_ratio / carved_ratio
    return {
        "h200_pooled_tps_ratio_exact": r_exact,
        "h200_pooled_tps_ratio_rounded": round(r_exact, 3),
        "h200_implied_step_time_ceiling_exact": r_exact / ADMISSION_NET_SPEEDUP_MIN,
        "max_total_step_time_ratio": max_total_step_time_ratio,
        "admission_net_speedup_min": ADMISSION_NET_SPEEDUP_MIN,
        "carved_step_time_ratio": carved_ratio,
        "max_external_drafter_overhead_ratio_over_carved": max_drafter_overhead_ratio,
        "max_external_drafter_overhead_pct_over_carved": 100.0 * (max_drafter_overhead_ratio - 1.0),
        "min_external_drafter_speedup_for_5pct": ADMISSION_NET_SPEEDUP_MIN * carved_ratio,
        "carving_alone_below_ceiling": carved_ratio < max_total_step_time_ratio,
    }


def decide_gate1_verdict(*, data_complete: bool, vram_headroom_ok: bool | None,
                         budget_results: Sequence[dict[str, Any]]) -> tuple[str, list[str]]:
    """Return (`ADMIT` | `HOLD` | `REJECT`, reasons) from budget qualification results.

    Each entry in `budget_results` has keys `carve_mib`, `budget_ok` (both arms), `greedy_ok` (both arms, greedy ceiling).
    Rules:
      * `HOLD` when measurements are incomplete/failed or VRAM headroom banner is missing (never ADMIT on partial data).
      * `REJECT` when observed VRAM headroom cannot fit the 1040 MiB BF16 drafter+taps budget, or when no carve budget
        leaves positive expert cache (within budget) and clears the exact greedy (R/1.05) carved step-time ceiling.
      * `ADMIT` when at least one carve budget fits VRAM headroom, stays within expert-cache cap and clears BOTH ceilings.
      * `HOLD` when at least one carve budget clears greedy but not all sampled ceilings (or only a subset of arms).
    """
    reasons: list[str] = []
    if not data_complete:
        reasons.append("live measurement set is incomplete or contains failed/invalid runs; refusing ADMIT on partial data")
        return "HOLD", reasons
    if vram_headroom_ok is None:
        reasons.append("missing VRAM headroom banner (no observed peak VRAM to verify 1040 MiB drafter+taps budget)")
        return "HOLD", reasons
    if vram_headroom_ok is not True:
        reasons.append(f"observed VRAM headroom ({CARD_VRAM_TOTAL_MIB:.0f} - peak_vram_auto) is below {DRAFTER_BF16_TAPS_MIB:.0f} MiB "
                       "BF16 drafter + taps/ring/scratch budget")
        return "REJECT", reasons
    if any(b.get("budget_ok") for b in budget_results):
        reasons.append("at least one carve budget preserves VRAM headroom and keeps carved MTP step-time inflation below "
                       "both exact greedy (R/1.05) and <1.212x (sampled) ceilings, leaving positive step-overhead budget for an "
                       "external drafter (still gated on Gate 2 readout oracle)")
        return "ADMIT", reasons
    if any(b.get("greedy_ok") for b in budget_results):
        reasons.append("at least one carve budget clears the exact greedy (R/1.05) step-time ceiling after carving, but not all "
                       "configurations clear the tighter <1.212x sampled ceiling")
        return "HOLD", reasons
    reasons.append("no carve budget clears the exact greedy (R/1.05) total-step-time ceiling with positive in-budget expert cache; "
                   "expert-cache eviction / PCIe H2D cost of carving consumes the external-drafter breakeven budget")
    return "REJECT", reasons


def compute_prompt_economics(auto_rows: Sequence[dict[str, Any]], carved_rows: Sequence[dict[str, Any]],
                             carve_mib_values: Sequence[int], *, card_total_mib: float = CARD_VRAM_TOTAL_MIB,
                             drafter_mib: float = DRAFTER_BF16_TAPS_MIB) -> dict[str, Any]:
    auto_arms = ("plain", "MTP-1", "MTP-3", "MTP-3 NC10-sweep0")
    carve_arms = ("MTP-3", "MTP-3 NC10-sweep0")
    auto_by_arm = {r["arm"]: r for r in auto_rows}

    def row_metrics_ok(r: dict[str, Any] | None) -> bool:
        if not r or not r.get("ok") or not r.get("metrics"):
            return False
        m = r["metrics"]
        return is_finite(m.get("tok_s")) and m["tok_s"] > 0 and is_finite(m.get("ms_step")) and m["ms_step"] > 0

    data_complete = all(row_metrics_ok(auto_by_arm.get(a)) for a in auto_arms)
    # P1 #10(b): every one of the 4 auto arms must report finite, strictly positive vram_used_mib.
    def auto_vram_ok(r: dict[str, Any] | None) -> bool:
        m = (r or {}).get("metrics") or {}
        return bool(row_metrics_ok(r) and is_finite(m.get("vram_used_mib")) and float(m["vram_used_mib"]) > 0)

    vram_auto_all_positive = all(auto_vram_ok(auto_by_arm.get(a)) for a in auto_arms)
    if not vram_auto_all_positive:
        data_complete = False
    auto_summary: dict[str, Any] = {}
    for a in auto_arms:
        r = auto_by_arm.get(a)
        m = (r or {}).get("metrics") or {}
        auto_summary[a] = {
            "ok": row_metrics_ok(r),
            "tok_s": m.get("tok_s"), "ms_step": m.get("ms_step"),
            "accept_a": m.get("accept_a"), "accept_b": m.get("accept_b"), "accept_pct": m.get("accept_pct"),
            "hit_rate_pct": m.get("hit_rate_pct"), "pcie_h2d_MiB": m.get("pcie_h2d_MiB"),
            "expert_cache_mib": m.get("expert_cache_mib"), "vram_used_mib": m.get("vram_used_mib"),
        }

    plain_tps = auto_summary["plain"]["tok_s"] if auto_summary["plain"]["ok"] else None
    mtp1_tps = auto_summary["MTP-1"]["tok_s"] if auto_summary["MTP-1"]["ok"] else None
    mtp3_tps = auto_summary["MTP-3"]["tok_s"] if auto_summary["MTP-3"]["ok"] else None
    auto_speedups = {
        "mtp1_over_plain_tps": (mtp1_tps / plain_tps) if (plain_tps and mtp1_tps) else None,
        "mtp3_over_plain_tps": (mtp3_tps / plain_tps) if (plain_tps and mtp3_tps) else None,
        "mtp3_over_mtp1_tps": (mtp3_tps / mtp1_tps) if (mtp1_tps and mtp3_tps) else None,
    }

    vram_vals = [auto_summary[a]["vram_used_mib"] for a in auto_arms
                 if is_finite(auto_summary[a]["vram_used_mib"])]
    peak_vram_auto_mib = max(vram_vals) if (vram_vals and vram_auto_all_positive) else None
    vram_headroom_mib = (card_total_mib - peak_vram_auto_mib) if peak_vram_auto_mib is not None else None
    vram_headroom_ok = ((vram_headroom_mib >= drafter_mib)
                        if (vram_auto_all_positive and vram_headroom_mib is not None and math.isfinite(vram_headroom_mib))
                        else None)

    carved_index: dict[tuple[str, int], dict[str, Any]] = {}
    for r in carved_rows:
        cm = r.get("carve_mib")
        if isinstance(cm, int) and r.get("budget_kind") == "carved":
            carved_index[(r["arm"], cm)] = r

    # P1 #10(a): exact tokens_sha256 parity across ALL expected auto and carved rows on this prompt.
    expected_parity_rows = (
        [auto_by_arm.get(a) for a in auto_arms]
        + [carved_index.get((arm, c)) for c in carve_mib_values for arm in carve_arms]
    )
    parity_shas = [(r or {}).get("tokens_sha256") for r in expected_parity_rows]
    tokens_parity_ok = bool(parity_shas) and all(isinstance(s, str) and bool(s) for s in parity_shas) and len(set(parity_shas)) == 1
    if not tokens_parity_ok:
        data_complete = False

    carve_entries: list[dict[str, Any]] = []
    budget_flags: list[dict[str, Any]] = []
    for carve in carve_mib_values:
        entry: dict[str, Any] = {"carve_mib": carve, "arms": {}}
        arm_greedy_flags: list[bool] = []
        arm_both_flags: list[bool] = []
        for arm in carve_arms:
            b_row = auto_by_arm.get(arm)
            c_row = carved_index.get((arm, carve))
            b_m = (b_row or {}).get("metrics") or {}
            c_m = (c_row or {}).get("metrics") or {}
            auto_mib = b_m.get("expert_cache_mib")
            budget_mib = compute_carved_budget_mib(auto_mib, carve) if auto_mib is not None else None
            obs_cache = c_m.get("expert_cache_mib")
            # P1 #10(c): observed carved cache must be strictly positive (> 0) and within budget (<= budget + 1.0 MiB).
            cache_cap_ok = bool(
                is_finite(obs_cache) and budget_mib is not None and budget_mib > 0
                and float(obs_cache) > 0.0 and float(obs_cache) <= budget_mib + 1.0
            )
            arm_ok = (row_metrics_ok(b_row) and row_metrics_ok(c_row) and budget_mib is not None and budget_mib > 0
                      and cache_cap_ok)
            if not arm_ok:
                data_complete = False
                entry["arms"][arm] = {
                    "ok": False, "budget_mib": budget_mib, "observed_carved_expert_mib": obs_cache,
                    "observed_within_budget": cache_cap_ok,
                    "clears_greedy": False, "clears_sampled": False,
                    "error": "missing/invalid baseline or carved run, carved expert budget <= 0, or observed carved cache <= 0 / over budget",
                }
                arm_greedy_flags.append(False)
                arm_both_flags.append(False)
                continue
            drop_pct = 100.0 * (b_m["tok_s"] - c_m["tok_s"]) / b_m["tok_s"]
            ms_delta = c_m["ms_step"] - b_m["ms_step"]
            ms_ratio = c_m["ms_step"] / b_m["ms_step"]
            extra_pcie = ((c_m["pcie_h2d_MiB"] - b_m["pcie_h2d_MiB"])
                          if is_finite(c_m.get("pcie_h2d_MiB")) and is_finite(b_m.get("pcie_h2d_MiB")) else None)
            hr_delta = ((c_m["hit_rate_pct"] - b_m["hit_rate_pct"])
                        if is_finite(c_m.get("hit_rate_pct")) and is_finite(b_m.get("hit_rate_pct")) else None)
            g_math = compute_step_time_breakeven(
                h200_base_tok_s=H200_GREEDY_TOK_S_BASE, h200_pooled_tok_s=H200_GREEDY_TOK_S_POOLED,
                max_total_step_time_ratio=MAX_TOTAL_STEP_TIME_RATIO_GREEDY,
                carved_ms_step=c_m["ms_step"], baseline_ms_step=b_m["ms_step"],
            )
            s_math = compute_step_time_breakeven(
                h200_base_tok_s=H200_SAMPLED_TOK_S_BASE, h200_pooled_tok_s=H200_SAMPLED_TOK_S_POOLED,
                max_total_step_time_ratio=MAX_TOTAL_STEP_TIME_RATIO_SAMPLED,
                carved_ms_step=c_m["ms_step"], baseline_ms_step=b_m["ms_step"],
            )
            entry["arms"][arm] = {
                "ok": True,
                "budget_mib": budget_mib,
                "observed_carved_expert_mib": obs_cache,
                "observed_within_budget": cache_cap_ok,
                "auto_expert_mib": auto_mib,
                "auto_tok_s": b_m["tok_s"], "carved_tok_s": c_m["tok_s"], "tok_s_drop_pct": drop_pct,
                "auto_ms_step": b_m["ms_step"], "carved_ms_step": c_m["ms_step"],
                "ms_step_delta": ms_delta, "ms_step_ratio": ms_ratio,
                "auto_pcie_h2d_MiB": b_m.get("pcie_h2d_MiB"), "carved_pcie_h2d_MiB": c_m.get("pcie_h2d_MiB"),
                "extra_pcie_h2d_MiB": extra_pcie,
                "auto_hit_rate_pct": b_m.get("hit_rate_pct"), "carved_hit_rate_pct": c_m.get("hit_rate_pct"),
                "hit_rate_delta_pct_points": hr_delta,
                "greedy_breakeven": g_math, "sampled_breakeven": s_math,
                "clears_greedy": cache_cap_ok and ms_ratio < MAX_TOTAL_STEP_TIME_RATIO_GREEDY,
                "clears_sampled": cache_cap_ok and ms_ratio < MAX_TOTAL_STEP_TIME_RATIO_SAMPLED,
            }
            arm_greedy_flags.append(bool(cache_cap_ok) and ms_ratio < MAX_TOTAL_STEP_TIME_RATIO_GREEDY)
            arm_both_flags.append(
                bool(cache_cap_ok) and ms_ratio < MAX_TOTAL_STEP_TIME_RATIO_GREEDY and ms_ratio < MAX_TOTAL_STEP_TIME_RATIO_SAMPLED
            )
        greedy_ok = bool(arm_greedy_flags) and all(arm_greedy_flags) and vram_headroom_ok is True
        budget_ok = greedy_ok and all(arm_both_flags)
        entry["vram_headroom_ok"] = vram_headroom_ok
        entry["greedy_ok"] = greedy_ok
        entry["budget_ok"] = budget_ok
        carve_entries.append(entry)
        budget_flags.append({"carve_mib": carve, "greedy_ok": greedy_ok, "budget_ok": budget_ok})

    verdict, reasons = decide_gate1_verdict(
        data_complete=data_complete, vram_headroom_ok=vram_headroom_ok, budget_results=budget_flags,
    )
    if not tokens_parity_ok:
        reasons.append("tokens_sha256 parity failed across this prompt's auto/carved runs (missing or mismatched token hash)")
    if not vram_auto_all_positive:
        reasons.append("one or more of the 4 auto arms lacks finite positive vram_used_mib")
    return {
        "verdict": verdict,
        "verdict_reasons": reasons,
        "data_complete": data_complete,
        "tokens_parity_ok": tokens_parity_ok,
        "tokens_sha256": parity_shas[0] if tokens_parity_ok else None,
        "vram_auto_all_positive": vram_auto_all_positive,
        "constants": {
            "card_vram_total_mib": card_total_mib, "drafter_bf16_taps_mib": drafter_mib,
            "h200_greedy_base_tok_s": H200_GREEDY_TOK_S_BASE, "h200_greedy_pooled_tok_s": H200_GREEDY_TOK_S_POOLED,
            "h200_greedy_ratio": H200_GREEDY_TOK_S_POOLED / H200_GREEDY_TOK_S_BASE,
            "h200_sampled_base_tok_s": H200_SAMPLED_TOK_S_BASE, "h200_sampled_pooled_tok_s": H200_SAMPLED_TOK_S_POOLED,
            "h200_sampled_ratio": H200_SAMPLED_TOK_S_POOLED / H200_SAMPLED_TOK_S_BASE,
            "admission_net_speedup_min": ADMISSION_NET_SPEEDUP_MIN,
            "max_total_step_time_ratio_greedy": MAX_TOTAL_STEP_TIME_RATIO_GREEDY,
            "max_total_step_time_ratio_sampled": MAX_TOTAL_STEP_TIME_RATIO_SAMPLED,
            "exact_greedy_ceiling": (H200_GREEDY_TOK_S_POOLED / H200_GREEDY_TOK_S_BASE) / ADMISSION_NET_SPEEDUP_MIN,
            "exact_sampled_ceiling": (H200_SAMPLED_TOK_S_POOLED / H200_SAMPLED_TOK_S_BASE) / ADMISSION_NET_SPEEDUP_MIN,
        },
        "auto_summary": auto_summary,
        "auto_speedups": auto_speedups,
        "peak_vram_auto_mib": peak_vram_auto_mib,
        "vram_headroom_mib": vram_headroom_mib,
        "vram_headroom_vs_drafter_ok": vram_headroom_ok,
        "carves": carve_entries,
    }


def combine_prompt_economics(econs: Sequence[dict[str, Any]]) -> tuple[str, list[str]]:
    """Combine per-prompt economics by INTERSECTING qualifying carve budgets across ALL prompts (P1 #11).

    A carve budget is only admitted if `budget_ok` on EVERY prompt simultaneously; disjoint per-prompt ADMIT
    verdicts (e.g. prompt A qualifies 1280 only, prompt B qualifies 2048 only) never union into ADMIT.
    """
    if not econs:
        return "HOLD", ["no per-prompt economics available"]
    budget_sets = [{c["carve_mib"] for c in (e.get("carves") or []) if c.get("budget_ok")} for e in econs]
    greedy_sets = [{c["carve_mib"] for c in (e.get("carves") or []) if c.get("greedy_ok")} for e in econs]
    common_budget = sorted(set.intersection(*budget_sets)) if budget_sets else []
    common_greedy = sorted(set.intersection(*greedy_sets)) if greedy_sets else []

    incomplete = any(
        (not e.get("data_complete")) or e.get("vram_headroom_vs_drafter_ok") is None for e in econs
    )
    if incomplete:
        return "HOLD", ["at least one prompt has incomplete/failed data or missing VRAM headroom banner; HOLD across campaign"]
    if common_budget and all(e.get("vram_headroom_vs_drafter_ok") is True for e in econs):
        return "ADMIT", [
            f"carve budget(s) {common_budget} MiB qualify (both arms, both ceilings, VRAM headroom and positive "
            "in-budget cache) on the INTERSECTION across ALL prompts (still gated on Gate 2 readout oracle)"
        ]
    if common_greedy:
        return "HOLD", [
            f"carve budget(s) {common_greedy} MiB clear greedy on ALL prompts but no common carve clears full sampled/budget "
            "ceilings across all prompts"
        ]
    if all(e.get("verdict") == "REJECT" for e in econs):
        return "REJECT", ["every prompt individually rejects all tested carve budgets"]
    return "HOLD", [
        f"no common carve budget qualifies across ALL prompts (per-prompt qualifying budget sets={[sorted(s) for s in budget_sets]}); "
        "disjoint per-prompt budgets are never unioned"
    ]


# ==================================================================================================
# Bounded one-shot subprocess runner with strict fault/reap accounting
# ==================================================================================================
def run_one_shot_bounded(cmd: list[str], env: dict[str, str], out_dir: Path, tag: str, *,
                         timeout_s: float = 1800.0, expected_card: int = 0, expected_gen: int | None = None,
                         expected_spec: int | None = None, expected_tau_cont: str | None = None,
                         expected_tau_verify: str | None = None, journal: Any = None,
                         fault_poll_interval_s: float = 0.5) -> dict[str, Any]:
    """Bounded one-shot child with direct file-spooled stdout/stderr, bounded poll loop and journal fault checks.

    P2 #7: child stdout/stderr write DIRECTLY to OS file descriptors (`stdout_path`/`stderr_path`), so output can never
    fill a 64 KiB pipe, block the child, or escape capture during timeout/SIGTERM/SIGKILL teardown. Files are read back
    only after bounded reap, and read/close errors are explicitly recorded (never silently swallowed).
    P1 #12: never calls blocking `communicate(timeout=...)`; polls `proc.poll()` on a deadline and checks `journal`
    fault status during execution, aborting bounded teardown early on timeout or journal fault/read failure.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stderr_path = out_dir / f"{tag}.stderr.log"
    stdout_path = out_dir / f"{tag}.stdout.log"
    stdout_faults_path = out_dir / f"{tag}.stdout_faults.log"
    stdout_faults_path.write_text("", encoding="utf-8")
    t0 = time.monotonic()
    deadline = t0 + max(0.0, float(timeout_s))
    timed_out = False
    journal_aborted = False
    io_errors: list[str] = []
    rc: int | None = None
    unreaped = False
    proc: subprocess.Popen | None = None
    out_fh = None
    err_fh = None
    poll_sleep = min(max(0.01, float(fault_poll_interval_s)), 0.5)
    try:
        out_fh = stdout_path.open("wb")
        err_fh = stderr_path.open("wb")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out_fh, stderr=err_fh, env=env)
        with p0._ACTIVE_LOCK:
            p0._ACTIVE_PROCS.add(proc)
        last_j_check: float | None = None
        while True:
            rc_now = proc.poll()
            if rc_now is not None:
                rc = rc_now
                break
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                break
            if journal is not None and (last_j_check is None or now - last_j_check >= poll_sleep):
                last_j_check = now
                try:
                    j_lines = journal.since_cursor()
                except Exception as exc:  # noqa: BLE001 - explicit error recorded, aborts run fail-closed
                    io_errors.append(f"journal fault-poll exception: {type(exc).__name__}: {exc}")
                    journal_aborted = True
                    break
                if j_lines is None or len(j_lines) > 0:
                    journal_aborted = True
                    io_errors.append(
                        "journal read failed during execution" if j_lines is None
                        else f"journal reported {len(j_lines)} new GPU fault line(s) during execution"
                    )
                    break
            time.sleep(min(poll_sleep, max(0.0, deadline - time.monotonic())))
        if proc.poll() is None:
            rc_r, unr = p0.reap_bounded(proc, close_stdin=True, grace_s=2.0, term_s=3.0, kill_wait_s=5.0)
            unreaped = bool(unr)
            if rc is None:
                rc = rc_r
        else:
            rc_c, unr_c = p0.reap_bounded(proc, close_stdin=True, grace_s=1.0, term_s=1.0, kill_wait_s=1.0)
            unreaped = bool(unr_c)
            if rc is None:
                rc = rc_c
    except Exception as exc:  # noqa: BLE001 - recorded explicitly and fails closed
        io_errors.append(f"runner exception: {type(exc).__name__}: {exc}")
        if proc is not None:
            try:
                rc_r, unr_r = p0.reap_bounded(proc, close_stdin=True, grace_s=2.0, term_s=3.0, kill_wait_s=5.0)
                if rc is None:
                    rc = rc_r
                unreaped = bool(unreaped or unr_r)
            except Exception as reap_exc:  # noqa: BLE001
                io_errors.append(f"teardown reap exception: {type(reap_exc).__name__}: {reap_exc}")
    finally:
        if proc is not None and proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception as exc:  # noqa: BLE001
                io_errors.append(f"stdin close error: {type(exc).__name__}: {exc}")
        for fh, label in ((out_fh, "stdout"), (err_fh, "stderr")):
            if fh is not None and not fh.closed:
                try:
                    fh.close()
                except Exception as exc:  # noqa: BLE001
                    io_errors.append(f"{label} file close error: {type(exc).__name__}: {exc}")
        if proc is not None and proc.poll() is not None:
            with p0._ACTIVE_LOCK:
                p0._ACTIVE_PROCS.discard(proc)

    wall_s = time.monotonic() - t0
    out_text = ""
    err_text = ""
    try:
        out_text = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
    except Exception as exc:  # noqa: BLE001
        io_errors.append(f"stdout log read failed: {type(exc).__name__}: {exc}")
    try:
        err_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
    except Exception as exc:  # noqa: BLE001
        io_errors.append(f"stderr log read failed: {type(exc).__name__}: {exc}")
    out_faults = p0.count_fault_lines(out_text)
    if out_faults:
        try:
            stdout_faults_path.write_text("\n".join(out_faults) + "\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            io_errors.append(f"stdout fault log write failed: {type(exc).__name__}: {exc}")
    err_faults = p0.count_fault_lines(err_text)
    unreaped = bool(unreaped or (proc is not None and proc.poll() is None))
    parsed = parse_nemochonk_run(
        out_text, err_text, expected_card=expected_card, expected_gen=expected_gen,
        expected_spec=expected_spec, expected_tau_cont=expected_tau_cont, expected_tau_verify=expected_tau_verify,
    )
    run_ok = bool(
        parsed["ok"] and not timed_out and not journal_aborted and not io_errors
        and rc == 0 and not unreaped and not out_faults and not err_faults
    )
    errors = list(parsed["errors"]) + list(io_errors)
    if timed_out:
        errors.append(f"subprocess timed out after {timeout_s:.1f}s")
    if journal_aborted:
        errors.append("aborted early due to journal GPU fault or journal read failure during execution")
    if rc != 0:
        errors.append(f"subprocess rc={rc} != 0")
    if unreaped:
        errors.append("subprocess unreaped after bounded teardown")
    if out_faults or err_faults:
        errors.append(f"GPU fault lines in stdout/stderr ({len(out_faults)}/{len(err_faults)})")
    return {
        "tag": tag, "cmd": cmd, "rc": rc, "timed_out": timed_out, "journal_aborted": journal_aborted,
        "unreaped": unreaped, "wall_s": round(wall_s, 3),
        "ok": run_ok, "errors": errors, "metrics": parsed["metrics"], "banner": parsed["banner"],
        "tokens_count": parsed["tokens_count"], "tokens_sha256": parsed["tokens_sha256"],
        "stdout_file": stdout_path.name, "stderr_file": stderr_path.name,
    }


# ==================================================================================================
# Gate 1 live plan and campaign
# ==================================================================================================
ARM_PLAIN = "plain"
ARM_MTP1 = "MTP-1"
ARM_MTP3 = "MTP-3"
ARM_SWEEP0 = "MTP-3 NC10-sweep0"
SWEEP0_TAU_CONT, SWEEP0_TAU_VERIFY = "1.8,1.8,0", "0,0,2.5"


def gate1_arm_specs() -> dict[str, dict[str, Any]]:
    return {
        ARM_PLAIN: {"spec": 0, "draft": False, "tau_cont": "0", "tau_verify": "0"},
        ARM_MTP1: {"spec": 1, "draft": True, "tau_cont": "0", "tau_verify": "0"},
        ARM_MTP3: {"spec": 3, "draft": True, "tau_cont": "0", "tau_verify": "0"},
        ARM_SWEEP0: {"spec": 3, "draft": True, "tau_cont": SWEEP0_TAU_CONT, "tau_verify": SWEEP0_TAU_VERIFY},
    }


def write_receipts(out_dir: Path, receipt: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt["out_dir"] = str(out_dir)
    j_path = out_dir / "nemochonk_723_gate1_receipt.json"
    m_path = out_dir / "nemochonk_723_gate1_receipt.md"
    tmp_j = j_path.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, j_path)
    m_path.write_text(render_markdown(receipt), encoding="utf-8")
    return j_path, m_path


def _fmt(v: Any, nd: int = 2) -> str:
    return f"{v:.{nd}f}" if is_finite(v) else "NA"


def render_markdown(receipt: dict[str, Any]) -> str:
    g2 = receipt.get("gate2_metadata_audit") or {}
    tlwu_ref = g2.get("tlwu_reference") or {}
    lines = [
        "# Track 3 — #723 Gate 1 + Gate 2 Receipt", "",
        f"- Created (UTC): `{receipt['created_utc']}`",
        f"- Mode: `{receipt['mode']}`",
        f"- Gate 1 verdict: **`{receipt.get('gate1_verdict')}`** · overall_ok=`{receipt.get('overall_ok')}`",
        f"- Model: `{receipt.get('model')}`",
        f"- `TOTAL_NEW_GPU_FAULTS`: `{receipt.get('TOTAL_NEW_GPU_FAULTS')}` (faults_clean=`{receipt.get('faults_clean')}`) · orphans: `{receipt.get('orphan_processes')}`",
        "", "## Gate 2 — Pure-CPU GGUF metadata audit (shard 1 header/KV/tensor-info only)", "",
        f"- `general.architecture`: `{g2.get('general_architecture')}` · `shard1_block_count` (`{g2.get('block_count_key')}`, scope `{g2.get('block_count_scope', 'shard1_only')}`): `{g2.get('block_count')}` (expected 40: `{g2.get('block_count_matches_40')}`)",
        f"- Distinct physical layer indices: count=`{g2.get('layer_index_count')}`, range `{g2.get('layer_index_min')}..{g2.get('layer_index_max')}`, contiguous_from_zero=`{g2.get('layer_indices_contiguous_from_zero')}`",
        f"- Tensor payload bytes read: `{g2.get('tensor_payload_bytes_read')}` · shard 2 exists: `{g2.get('shard2_exists')}` (`{g2.get('shard2_path')}`)",
        f"- `gate2_readout_oracle_required`: **`{g2.get('gate2_readout_oracle_required')}`**",
        f"- Explicit mismatch vs `{tlwu_ref.get('checkpoint', TLWU_MODEL)}` (`num_target_layers={tlwu_ref.get('num_target_layers', TLWU_NUM_TARGET_LAYERS)}`, `tap_mode={tlwu_ref.get('tap_mode', TLWU_TAP_MODE)}`, IDs `{tlwu_ref.get('tap_layer_ids', TLWU_TAP_LAYER_IDS)}`): `{g2.get('tlwu_mismatch')}`",
    ]
    for reason in g2.get("mismatch_reasons") or []:
        lines.append(f"  - {reason}")
    if receipt.get("mode") != "metadata-only":
        lines += ["", "## Gate 1 — Fixed-residency economics per prompt", ""]
        for pid, econ in (receipt.get("gate1_economics_by_prompt") or {}).items():
            lines += [f"### `{pid}` — verdict `{econ['verdict']}`", ""]
            lines += [f"- Peak `auto` VRAM: `{_fmt(econ['peak_vram_auto_mib'], 1)}` MiB -> headroom (`{CARD_VRAM_TOTAL_MIB:.0f} - peak_vram_auto`): "
                      f"`{_fmt(econ['vram_headroom_mib'], 1)}` MiB vs `{DRAFTER_BF16_TAPS_MIB:.0f}` MiB drafter+taps (ok=`{econ['vram_headroom_vs_drafter_ok']}`)"]
            for r in econ["verdict_reasons"]:
                lines.append(f"- Verdict note: {r}")
            lines += ["", "| Arm (auto) | tok/s | ms/step | accept | hit % | PCIe H2D MiB | Expert MiB |", "|---|---:|---:|---|---:|---:|---:|"]
            for arm, a in econ["auto_summary"].items():
                acc = (f"{a['accept_a']}/{a['accept_b']}" if a.get("accept_a") is not None else "NA")
                lines.append(f"| {arm} | {_fmt(a['tok_s'])} | {_fmt(a['ms_step'], 3)} | {acc} | {_fmt(a.get('hit_rate_pct'))} | "
                             f"{_fmt(a.get('pcie_h2d_MiB'), 1)} | {_fmt(a.get('expert_cache_mib'), 0)} |")
            lines += ["", "| Carve MiB | Arm | Budget MiB | tok/s drop % | ms/step Δ | extra PCIe MiB | max drafter overhead greedy / sampled | Clears greedy (R/1.05) / <1.212 |",
                      "|---:|---|---:|---:|---:|---:|---|---|"]
            for ce in econ["carves"]:
                for arm, a in ce["arms"].items():
                    if not a.get("ok"):
                        lines.append(f"| {ce['carve_mib']} | {arm} | {a.get('budget_mib')} | NA | NA | NA | NA | False |")
                        continue
                    g, s = a["greedy_breakeven"], a["sampled_breakeven"]
                    lines.append(
                        f"| {ce['carve_mib']} | {arm} | {a['budget_mib']} | {_fmt(a['tok_s_drop_pct'])}% | {_fmt(a['ms_step_delta'], 3)} "
                        f"| {_fmt(a.get('extra_pcie_h2d_MiB'), 1)} | {_fmt(g['max_external_drafter_overhead_pct_over_carved'], 2)}% / "
                        f"{_fmt(s['max_external_drafter_overhead_pct_over_carved'], 2)}% | {a['clears_greedy']} / {a['clears_sampled']} |"
                    )
            lines.append("")
    if receipt.get("fatal_error"):
        lines += ["", f"Fatal error: `{receipt['fatal_error']}`", ""]
    return "\n".join(lines)


# ==================================================================================================
# Campaign entry points
# ==================================================================================================
def run_metadata_only(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": utc_now(), "mode": "metadata-only", "model": str(args.model),
        "gate2_readout_oracle_required": True, "gate1": {"skipped": True, "reason": "--metadata-only"},
        "TOTAL_NEW_GPU_FAULTS": 0, "faults_clean": True, "orphan_processes": 0, "fatal_error": None,
    }
    try:
        audit = audit_gguf_metadata(args.model)
        receipt["gate2_metadata_audit"] = audit
        receipt["gate1_verdict"] = "NOT_RUN_METADATA_ONLY"
        receipt["overall_ok"] = bool(audit["ok"])
    except Exception as exc:  # noqa: BLE001
        receipt["fatal_error"] = f"{type(exc).__name__}: {exc}"
        receipt["gate1_verdict"] = "NOT_RUN_METADATA_ONLY"
        receipt["overall_ok"] = False
    write_receipts(out_dir, receipt)
    print(f"GATE2_METADATA_OK={1 if receipt['overall_ok'] else 0}")
    print("TOTAL_NEW_GPU_FAULTS=0")
    return (0 if receipt["overall_ok"] else 1), receipt


def run_live(args: argparse.Namespace, *, journal: Any = None) -> tuple[int, dict[str, Any]]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = resolve_binary(args.binary)
    carve_values = parse_carve_mib(args.carve_mib)
    prompt_ids = [p.strip() for p in args.prompts.split(",") if p.strip()]
    for pid in prompt_ids:
        if pid not in nc10.PROMPTS:
            raise SystemExit(f"unknown prompt id {pid!r}; choose from {sorted(nc10.PROMPTS)}")

    receipt: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": utc_now(), "mode": "live-gate1+gate2", "card": args.card,
        "ctx": args.ctx, "kv": args.kv, "mode_quality": "lossless", "binary": str(binary),
        "model": str(args.model), "draft": str(args.draft), "carve_mib": carve_values,
        "gen_tokens": args.gen_tokens, "prompts": prompt_ids, "tags": [],
        "runs": [], "gate1_economics_by_prompt": {}, "gate2_readout_oracle_required": True,
        "TOTAL_NEW_GPU_FAULTS": -1, "total_new_gpu_faults": -1, "faults_clean": False, "journal_ok": False,
        "orphan_processes": 0, "unreaped_processes": 0, "aborted": False, "fatal_error": None,
        "overall_ok": False,
    }

    tags: list[str] = []
    max_orphans_seen = 0
    # P2 #8: journal state stays unverified (journal_ok=False, faults_clean=False, faults=-1) until preflight
    # journal construction AND cursor read both succeed. Never fabricate clean journal on early exception.
    journal_preflight_ok = False
    try:
        audit = audit_gguf_metadata(args.model)
        receipt["gate2_metadata_audit"] = audit
        if journal is None:
            journal = p0.FaultJournal()  # strict kernel journal cursor; fail closed on error
        if not Path(binary).is_file():
            raise FileNotFoundError(f"--binary not found: {binary}")
        if not Path(args.draft).is_file():
            raise FileNotFoundError(f"--draft not found: {args.draft}")
        specs = gate1_arm_specs()
        # Preflight journal check before first GPU launch (fail closed on read failure).
        pre_j = journal.since_cursor() if journal is not None else None
        if pre_j is None:
            raise RuntimeError("kernel journal read failed at preflight (fail-closed)")
        journal_preflight_ok = True
        receipt["journal_ok"] = True

        for pid in prompt_ids:
            prompt_text = nc10.PROMPTS[pid]
            auto_rows: list[dict[str, Any]] = []
            carved_rows: list[dict[str, Any]] = []
            run_plan: list[dict[str, Any]] = []
            for arm_label in (ARM_PLAIN, ARM_MTP1, ARM_MTP3, ARM_SWEEP0):
                run_plan.append({"arm": arm_label, "budget_kind": "auto", "carve_mib": 0, "budget_env": "auto",
                                 "is_auto": True})
            # Carved runs depend on observed auto expert MiB per arm, resolved after auto runs complete.
            executed_auto: dict[str, dict[str, Any]] = {}
            for item in run_plan:
                arm = item["arm"]
                sp = specs[arm]
                env = build_gate1_env(vram_experts="auto", tau_cont=sp["tau_cont"], tau_verify=sp["tau_verify"],
                                      card=args.card)
                tag = f"g1_{pid}_auto_{re.sub(r'[^A-Za-z0-9]+', '_', arm)}"
                cmd = build_nemochonk_cmd(
                    binary, model=args.model, prompt_text=prompt_text, gen=args.gen_tokens,
                    draft=args.draft if sp["draft"] else None, spec=sp["spec"],
                    card=args.card, ctx=args.ctx, kv=args.kv, mode="lossless",
                )
                tags.append(tag)
                row = run_one_shot_bounded(
                    cmd, env, out_dir, tag, timeout_s=args.timeout, expected_card=args.card,
                    expected_gen=args.gen_tokens, expected_spec=sp["spec"],
                    expected_tau_cont=sp["tau_cont"] if sp["draft"] else None,
                    expected_tau_verify=sp["tau_verify"] if sp["draft"] else None,
                    journal=journal,
                )
                row.update({"prompt_id": pid, "arm": arm, "budget_kind": "auto", "carve_mib": 0,
                            "budget_env": "auto", "requested_spec": sp["spec"], "kv": args.kv, "mode": "lossless"})
                auto_rows.append(row)
                receipt["runs"].append(row)
                executed_auto[arm] = row
                # P1 #12: timeout or mid-run journal abort ALWAYS aborts the campaign immediately — never launch next stage.
                if row.get("timed_out") or row.get("journal_aborted"):
                    receipt["aborted"] = True
                    kind = "timed out" if row.get("timed_out") else "aborted on journal fault/read error"
                    raise RuntimeError(
                        f"stage {tag} {kind} (timed_out={row.get('timed_out')}, unreaped={row.get('unreaped')}); "
                        "aborting campaign immediately, refusing to launch subsequent stages"
                    )
                # Fail closed on any new GPU fault after each launch; never loop/retry.
                tally_so_far = p0.collect_fault_tally(journal, out_dir, tags)
                if not tally_so_far.get("faults_clean"):
                    receipt["aborted"] = True
                    raise RuntimeError(f"GPU fault tally not clean after {tag}: {tally_so_far}")
                if row["unreaped"]:
                    receipt["aborted"] = True
                    raise RuntimeError(f"unreaped process after {tag}; aborting campaign fail-closed")
                write_receipts(out_dir, receipt)

            for arm in (ARM_MTP3, ARM_SWEEP0):
                auto_mib = (executed_auto[arm].get("metrics") or {}).get("expert_cache_mib")
                if auto_mib is None:
                    raise RuntimeError(f"auto run for {arm} missing expert_cache_mib; cannot compute carved budget")
                for carve in carve_values:
                    budget = compute_carved_budget_mib(auto_mib, carve)
                    sp = specs[arm]
                    env = build_gate1_env(vram_experts=budget, tau_cont=sp["tau_cont"],
                                          tau_verify=sp["tau_verify"], card=args.card)
                    tag = f"g1_{pid}_carve{carve}_{re.sub(r'[^A-Za-z0-9]+', '_', arm)}"
                    cmd = build_nemochonk_cmd(
                        binary, model=args.model, prompt_text=prompt_text, gen=args.gen_tokens,
                        draft=args.draft if sp["draft"] else None, spec=sp["spec"],
                        card=args.card, ctx=args.ctx, kv=args.kv, mode="lossless",
                    )
                    tags.append(tag)
                    row = run_one_shot_bounded(
                        cmd, env, out_dir, tag, timeout_s=args.timeout, expected_card=args.card,
                        expected_gen=args.gen_tokens, expected_spec=sp["spec"],
                        expected_tau_cont=sp["tau_cont"], expected_tau_verify=sp["tau_verify"],
                        journal=journal,
                    )
                    row.update({"prompt_id": pid, "arm": arm, "budget_kind": "carved", "carve_mib": carve,
                                "budget_env": budget, "computed_budget_mib": budget,
                                "requested_spec": sp["spec"], "kv": args.kv, "mode": "lossless"})
                    carved_rows.append(row)
                    receipt["runs"].append(row)
                    if row.get("timed_out") or row.get("journal_aborted"):
                        receipt["aborted"] = True
                        kind = "timed out" if row.get("timed_out") else "aborted on journal fault/read error"
                        raise RuntimeError(
                            f"carved stage {tag} {kind} (timed_out={row.get('timed_out')}, unreaped={row.get('unreaped')}); "
                            "aborting campaign immediately, refusing to launch subsequent stages"
                        )
                    tally_so_far = p0.collect_fault_tally(journal, out_dir, tags)
                    if not tally_so_far.get("faults_clean"):
                        receipt["aborted"] = True
                        raise RuntimeError(f"GPU fault tally not clean after {tag}: {tally_so_far}")
                    if row["unreaped"]:
                        receipt["aborted"] = True
                        raise RuntimeError(f"unreaped process after {tag}; aborting campaign fail-closed")
                    write_receipts(out_dir, receipt)

            econ = compute_prompt_economics(auto_rows, carved_rows, carve_values)
            econ["max_orphans_seen"] = max_orphans_seen
            receipt["gate1_economics_by_prompt"][pid] = econ
            write_receipts(out_dir, receipt)

    except BaseException as exc:  # noqa: BLE001
        receipt["aborted"] = True
        receipt["fatal_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with p0._ACTIVE_LOCK:
            still_alive = [p for p in p0._ACTIVE_PROCS if p.poll() is None]
        # Last-resort bounded cleanup of any tracked leftover process from this campaign.
        for p in still_alive:
            try:
                p0.reap_bounded(p, close_stdin=False, grace_s=2.0, term_s=2.0, kill_wait_s=2.0)
            except Exception:
                pass
        with p0._ACTIVE_LOCK:
            unreaped_final = sum(1 for p in p0._ACTIVE_PROCS if p.poll() is None)
        tally = None
        if journal is not None and journal_preflight_ok:
            try:
                tally = p0.collect_fault_tally(journal, out_dir, tags)
            except Exception as tally_exc:  # noqa: BLE001 - fail closed, never fabricate clean journal
                receipt["aborted"] = True
                if receipt["fatal_error"] is None:
                    receipt["fatal_error"] = f"final fault tally exception: {type(tally_exc).__name__}: {tally_exc}"
        if tally is None or tally.get("journal_ok") is not True:
            # Unverified journal (constructor/read/preflight failure or journal==None) or unconfirmed tally:
            # keep faults_clean=False, journal_ok=False, total_new_gpu_faults=-1 (never 0/True/True).
            stderr_n = 0
            stdout_n = 0
            for t in tags:
                sf = out_dir / f"{t}.stderr.log"
                of = out_dir / f"{t}.stdout_faults.log"
                if sf.exists():
                    stderr_n += len(p0.count_fault_lines(sf.read_text(encoding="utf-8", errors="replace")))
                if of.exists():
                    stdout_n += len(p0.count_fault_lines(of.read_text(encoding="utf-8", errors="replace")))
            tally = {
                "total_new_gpu_faults": -1, "faults_clean": False, "journal_ok": False,
                "journal_fault_lines": -1, "stderr_fault_lines": stderr_n, "stdout_fault_lines": stdout_n,
            }
        receipt["tally"] = tally
        receipt["journal_ok"] = bool(tally.get("journal_ok")) and journal_preflight_ok
        receipt["faults_clean"] = bool(tally.get("faults_clean")) and receipt["journal_ok"]
        receipt["TOTAL_NEW_GPU_FAULTS"] = tally.get("total_new_gpu_faults", -1) if receipt["journal_ok"] else -1
        receipt["total_new_gpu_faults"] = receipt["TOTAL_NEW_GPU_FAULTS"]
        receipt["unreaped_processes"] = unreaped_final
        receipt["orphan_processes"] = unreaped_final
        by_prompt = receipt["gate1_economics_by_prompt"]
        all_prompts_present = bool(prompt_ids) and all(pid in by_prompt for pid in prompt_ids)
        # P1 #13: every prompt's data_complete is part of measurement integrity.
        prompts_data_complete = all_prompts_present and all(
            bool(by_prompt[pid].get("data_complete")) for pid in prompt_ids
        )
        g2_ok = bool((receipt.get("gate2_metadata_audit") or {}).get("ok"))
        measurement_integrity_ok = bool(
            not receipt["aborted"] and receipt["fatal_error"] is None and prompts_data_complete
            and receipt["journal_ok"] and receipt["faults_clean"] and receipt["TOTAL_NEW_GPU_FAULTS"] == 0
            and receipt["orphan_processes"] == 0 and unreaped_final == 0 and g2_ok
            and len(receipt["runs"]) > 0 and all(r.get("ok") for r in receipt["runs"])
        )
        if measurement_integrity_ok:
            g1_verdict, g1_reasons = combine_prompt_economics([by_prompt[pid] for pid in prompt_ids])
        else:
            g1_verdict, g1_reasons = "HOLD", [
                "measurement_integrity_ok=False (incomplete/failed run, per-prompt data_complete=False, over-budget/zero "
                "carved cache, token mismatch, timeout, late GPU/journal fault, unreaped/orphan process, or Gate 2 failure); "
                "gate1_verdict forced to HOLD"
            ]
        receipt["gate1_verdict"] = g1_verdict
        receipt["gate1_verdict_reasons"] = g1_reasons
        receipt["measurement_integrity_ok"] = measurement_integrity_ok
        receipt["overall_ok"] = measurement_integrity_ok
        write_receipts(out_dir, receipt)

    print(f"GATE1_VERDICT={receipt['gate1_verdict']}")
    print(f"TOTAL_NEW_GPU_FAULTS={receipt['TOTAL_NEW_GPU_FAULTS']}")
    print(f"FINAL_PASS={1 if receipt['overall_ok'] else 0}")
    return (0 if receipt["overall_ok"] else 1), receipt


# ==================================================================================================
# CPU-only self-test
# ==================================================================================================
def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_synthetic_gguf(path: Path, *, arch: str = "nemochonk", block_count: Any = 40,
                         layer_indices: Sequence[int] = range(40),
                         block_count_vtype: int | None = 4, extra_kv_bytes: int = 0) -> int:
    """Write a valid minimal GGUF v3 header/KV/tensor-info table + dummy payload. Returns exact header table end offset."""
    kvs: list[bytes] = []
    kvs.append(_pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str(arch))
    if block_count_vtype == 4:
        kvs.append(_pack_gguf_str("nemochonk.block_count") + struct.pack("<I", 4) + struct.pack("<I", int(block_count)))
    elif block_count_vtype == 6:
        kvs.append(_pack_gguf_str("nemochonk.block_count") + struct.pack("<I", 6) + struct.pack("<f", float(block_count)))
    elif block_count_vtype == 8:
        kvs.append(_pack_gguf_str("nemochonk.block_count") + struct.pack("<I", 8) + _pack_gguf_str(str(block_count)))
    elif block_count_vtype is not None:
        raise ValueError(f"unsupported test block_count_vtype {block_count_vtype}")
    if extra_kv_bytes > 0:
        kvs.append(_pack_gguf_str("tokenizer.chat_template") + struct.pack("<I", 8) + _pack_gguf_str("T" * extra_kv_bytes))
    kvs.append(_pack_gguf_str("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32))
    kvs.append(_pack_gguf_str("test.int") + struct.pack("<I", 5) + struct.pack("<i", -7))
    kvs.append(_pack_gguf_str("test.float") + struct.pack("<I", 6) + struct.pack("<f", 1.25))
    kvs.append(_pack_gguf_str("test.bool") + struct.pack("<I", 7) + struct.pack("<B", 1))
    # Arrays: uint64 scalar array (skipped via seek) and non-ASCII string array (strings skipped via seek).
    u64_vals = [11, 22, 33, 44, 55]
    kvs.append(_pack_gguf_str("test.u64arr") + struct.pack("<I", 9) + struct.pack("<IQ", 10, len(u64_vals))
               + b"".join(struct.pack("<Q", x) for x in u64_vals))
    s_arr = ["alpha", "héllo-世界", "gamma"]
    kvs.append(_pack_gguf_str("tokenizer.ggml.dummy_tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(s_arr))
               + b"".join(_pack_gguf_str(s) for s in s_arr))

    names = [f"blk.{i}.attn_q.weight" for i in layer_indices] + ["token_embd.weight", "output.weight"]
    tinfos: list[bytes] = []
    for idx, name in enumerate(names):
        dims = (16, 32) if idx < len(layer_indices) else (32, 64)
        tinfos.append(_pack_gguf_str(name) + struct.pack("<I", 2) + struct.pack("<QQ", *dims)
                      + struct.pack("<IQ", 2, idx * 4096))
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tinfos), len(kvs)) + b"".join(kvs) + b"".join(tinfos)
    aligned = (len(header) + 31) // 32 * 32
    payload = b"\xab" * (65536 + (aligned - len(header)))
    path.write_bytes(header + b"\x00" * (aligned - len(header)) + payload)
    return len(header)


def self_test() -> int:
    checks = 0
    failures: list[str] = []

    def ck(cond: bool, label: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(label)
            print(f"FAIL: {label}", file=sys.stderr)
        else:
            print(f"ok {checks} - {label}")

    # 0. CLI defaults exact per specification.
    a0 = build_parser().parse_args([])
    ck(a0.binary == "arcane/build/b70_engine" and a0.card == 0 and a0.ctx == 4096 and a0.kv == "f16"
       and a0.carve_mib == "1280,2048" and a0.gen_tokens == 64 and a0.out_dir == "/tmp/wave723_live"
       and a0.model == DEFAULT_MODEL and a0.draft == DEFAULT_DRAFT and not a0.metadata_only and not a0.self_test,
       "CLI parser defaults match specification (--binary/--model/--draft/--card/--ctx/--kv/--carve-mib/--gen-tokens/--out-dir)")
    ck(parse_carve_mib("1280,2048") == [1280, 2048] and parse_carve_mib("0,512") == [0, 512], "carve-mib list parsing")

    # 1. Synthetic mini-GGUF parser (pure CPU TemporaryDirectory).
    with tempfile.TemporaryDirectory(prefix="nc723_gguf_") as td:
        tdp = Path(td)
        full_path = tdp / "NemoChonk-UD-Q4_K_XL-00001-of-00002.gguf"
        header_end = write_synthetic_gguf(full_path, block_count=40, layer_indices=range(40))
        # Create shard 2 dummy file so existence reporting is exercised (never read).
        shard2 = full_path.with_name("NemoChonk-UD-Q4_K_XL-00002-of-00002.gguf")
        shard2.write_bytes(b"shard-two-placeholder")
        audit = audit_gguf_metadata(full_path)
        ck(audit["ok"] and audit["general_architecture"] == "nemochonk" and audit["block_count"] == 40
           and audit["block_count_key"] == "nemochonk.block_count" and audit["block_count_matches_40"],
           f"GGUF parser reads general.architecture and block_count=40 (got {audit['block_count']})")
        ck(audit["layer_indices"] == list(range(40)) and audit["layer_index_count"] == 40
           and audit["layer_indices_contiguous_from_zero"] and audit["layer_index_max"] == 39,
           "GGUF tensor table yields distinct physical layer indices 0..39")
        ck(audit["tensor_info_end_offset"] == header_end and audit["tensor_payload_bytes_read"] == 0
           and audit["header_bytes_actually_read"] < header_end,
           f"GGUF reader stops at tensor-info end ({audit['tensor_info_end_offset']} == {header_end}) with 0 payload bytes read")
        ck(audit["shard2_exists"] is True and audit["shard2_size_bytes"] == len(b"shard-two-placeholder")
           and audit["shard2_path"].endswith("-00002-of-00002.gguf"), "shard 2 path derived and stat-checked without reading")
        ck(audit["shard1_block_count"] == 40 and audit["block_count_scope"] == "shard1_only",
           "block_count scope explicitly identified as shard-1-only (shard1_block_count)")
        ck(audit["payload_boundary_respected"] is True and audit["unbuffered_reads"] is True
           and audit["tensor_payload_bytes_read"] == 0
           and audit["max_physical_read_offset"] == audit["tensor_info_end_offset"] <= audit["tensor_payload_start_offset"],
           "P2 #9: unbuffered physical read end equals tensor-info end and never crosses payload_start_offset")

        full72_path = tdp / "M72-00001-of-00002.gguf"
        write_synthetic_gguf(full72_path, block_count=72, layer_indices=range(72))
        default72_rejected = False
        try:
            audit_gguf_metadata(full72_path)
        except ValueError:
            default72_rejected = True
        a72_readout = audit_gguf_metadata(full72_path, expected_block_count=72)
        orig_tap_mode = globals()["TLWU_TAP_MODE"]
        try:
            globals()["TLWU_TAP_MODE"] = "identity"
            a72_identity = audit_gguf_metadata(full72_path, expected_block_count=72)
        finally:
            globals()["TLWU_TAP_MODE"] = orig_tap_mode
        ck(default72_rejected, "default audit_gguf_metadata rejects nemochonk.block_count=72 (!= expected 40)")
        ck(a72_readout["tlwu_mismatch"] is True and a72_identity["tlwu_mismatch"] is False
           and a72_identity["mismatch_reasons"] == [] and a72_identity["tensor_payload_bytes_read"] == 0,
           "tlwu_mismatch computed conditionally from block_count and tap_mode (False for 72-block identity)")
        ck(audit["gate2_readout_oracle_required"] is True and audit["tlwu_mismatch"] is True
           and audit["tlwu_reference"] == {"checkpoint": TLWU_MODEL, "num_target_layers": 72, "tap_mode": "readout",
                                           "tap_layer_ids": [5, 21, 39, 57, 72]}
           and audit["tap_ids_out_of_physical_range"] == [57, 72],
           "explicit mismatch vs tlwu (72 layers, readout taps [5,21,39,57,72]) recorded with oracle required")

        sparse_path = tdp / "sparse.gguf"
        write_synthetic_gguf(sparse_path, block_count=40, layer_indices=[0, 3, 7, 39])
        a_sparse = audit_gguf_metadata(sparse_path)
        ck(a_sparse["layer_indices"] == [0, 3, 7, 39] and not a_sparse["layer_indices_contiguous_from_zero"]
           and a_sparse["layer_index_count"] == 4 and a_sparse["shard2_exists"] is False,
           "distinct layer indices read from tensor names even when sparse/non-contiguous")

        bad_path = tdp / "bad.gguf"
        bad_path.write_bytes(b"NOPE" + b"\x00" * 100)
        bad_raised = False
        try:
            audit_gguf_metadata(bad_path)
        except ValueError:
            bad_raised = True
        trunc_raised = False
        trunc_path = tdp / "trunc.gguf"
        raw = full_path.read_bytes()
        trunc_path.write_bytes(raw[: header_end // 2])
        try:
            audit_gguf_metadata(trunc_path)
        except (ValueError, struct.error):
            trunc_raised = True
        ck(bad_raised and trunc_raised, "corrupt magic and truncated GGUF fail closed with exceptions")

        # P2 #10: reject unrelated arch (even with numeric block_count=40), non-integral/float/string/missing block_count.
        def _raises_value(fn: Any) -> bool:
            try:
                fn()
            except ValueError:
                return True
            return False

        p_wrong_arch = tdp / "llama_arch.gguf"
        write_synthetic_gguf(p_wrong_arch, arch="llama", block_count=40)
        p_float_bc = tdp / "float_bc.gguf"
        write_synthetic_gguf(p_float_bc, block_count=40.0, block_count_vtype=6)
        p_str_bc = tdp / "str_bc.gguf"
        write_synthetic_gguf(p_str_bc, block_count="40", block_count_vtype=8)
        p_missing_bc = tdp / "missing_bc.gguf"
        write_synthetic_gguf(p_missing_bc, block_count_vtype=None)
        p_wrong_bc = tdp / "wrong_bc.gguf"
        write_synthetic_gguf(p_wrong_bc, block_count=39)
        ck(_raises_value(lambda: audit_gguf_metadata(p_wrong_arch))
           and _raises_value(lambda: audit_gguf_metadata(p_float_bc))
           and _raises_value(lambda: audit_gguf_metadata(p_str_bc))
           and _raises_value(lambda: audit_gguf_metadata(p_missing_bc))
           and _raises_value(lambda: audit_gguf_metadata(p_wrong_bc)),
           "P2 #10: rejects non-nemochonk arch with numeric block_count=40 and non-int/wrong block_count (float 40.0, str '40', missing, 39)")

        # Aggregate metadata byte cap and seek-skip of large unneeded KV values without retaining them.
        p_big_kv = tdp / "big_kv.gguf"
        write_synthetic_gguf(p_big_kv, extra_kv_bytes=2 * 1024 * 1024)
        a_big_kv = audit_gguf_metadata(p_big_kv)
        orig_cap = globals()["MAX_GGUF_METADATA_BYTES"]
        try:
            globals()["MAX_GGUF_METADATA_BYTES"] = 128
            cap_rejected = _raises_value(lambda: audit_gguf_metadata(full_path))
        finally:
            globals()["MAX_GGUF_METADATA_BYTES"] = orig_cap
        ck(a_big_kv["ok"] and a_big_kv["tensor_payload_bytes_read"] == 0
           and a_big_kv["header_bytes_actually_read"] < a_big_kv["tensor_info_end_offset"] - 1_500_000
           and cap_rejected,
           "P2 #10: 2 MiB unneeded KV string seek-skipped (not read/retained) and aggregate metadata byte cap fails closed")

        # P2 #9: direct _GGUFCursor test proves max_physical_read_end reflects real bytes read past boundary (not hardcoded 0).
        raw_cursor_file = tdp / "cursor_raw.bin"
        raw_cursor_file.write_bytes(bytes(range(256)) * 32)
        with open(raw_cursor_file, "rb", buffering=0) as rf:
            rc_cur = _GGUFCursor(rf, 8192)
            rc_cur.read_exact(100)
            end_after_first_read = rc_cur.max_physical_read_end
            rc_cur.skip_exact(900)  # seek to offset 1000; must NOT advance physical read extent
            end_after_seek = rc_cur.max_physical_read_end
            rc_cur.read_exact(400)  # physically reads offsets 1000..1399 -> end 1400, 376 bytes past boundary 1024
            boundary_test_off = 1024
            overread = max(0, rc_cur.max_physical_read_end - boundary_test_off)
        with open(raw_cursor_file, "rb", buffering=0) as rf2:
            c_cap = _GGUFCursor(rf2, 8192)
            c_cap.meta_base = 0
            c_cap.meta_byte_cap = 150
            c_cap.read_exact(100)
            skip_cap_rejected = _raises_value(lambda: c_cap.skip_exact(60))
        ck(end_after_first_read == 100 and end_after_seek == 100 and overread == 376 and skip_cap_rejected,
           "P2 #9: physical max_read_end ignores seeks, tracks exact 376 over-read bytes past offset 1024, skip counts to byte cap")

    # 2. Stderr parser against real-shaped nc10 banners and real nemochonk_graph.hpp formats.
    synth_out, synth_err = nc10._synth_io()
    synth_err_full = synth_err + (
        "\n[b70_engine] Loaded NemoChonk (arch=nemochonk) on card(s) 0 | ctx=4096 slots=1 kv=f16 mode=lossless "
        "mtp=3 | VRAM=29.80 GiB | 250.00s\n"
    )
    p_mtp = parse_nemochonk_run(synth_out, synth_err_full, expected_card=0, expected_gen=128, expected_spec=3,
                                expected_tau_cont="0", expected_tau_verify="0")
    m = p_mtp["metrics"] or {}
    ck(p_mtp["ok"] and p_mtp["errors"] == [] and m.get("steps") == 73 and m.get("steps_source") == "spec_steps",
       f"parser accepts nc10 synthetic real banners with positive spec steps (errors={p_mtp['errors']})")
    ck(m.get("tok_s") == 42.63 and abs(m["ms_step"] - 2979.12 / 73) < 1e-9
       and (m["accept_a"], m["accept_b"]) == (54, 215) and m["hit_rate_pct"] == 85.02
       and m["pcie_h2d_MiB"] == 17451.6 and m["expert_cache_mib"] == 22682.0
       and abs(m["vram_used_mib"] - 29.80 * 1024.0) < 1e-6,
       "parser extracts tok/s, ms/step, accept_a/b, hit %, PCIe H2D MiB, auto expert MiB, and VRAM MiB")

    real_fmt_err = synth_err.replace(
        "[nemochonk] expert cache: 22682 MiB, advise=1 prewarm=ram",
        "[nemochonk] expert cache: 22682 MiB, 49.6% of the experts, advise=1 prewarm=ram",
    ) + "\n[b70_engine] Loaded X | VRAM=30.10 GiB | 100.0s\n"
    p_real = parse_nemochonk_run(synth_out, real_fmt_err, expected_card=0, expected_gen=128, expected_spec=3)
    ck(p_real["ok"] and p_real["metrics"]["expert_cache_mib"] == 22682.0
       and p_real["banner"]["expert_cache_pct"] == 49.6, "parser matches real nemochonk_graph.hpp expert cache % banner")

    plain_out = (
        "PREFILL 5 tok in 10.00 ms (500.0 tok/s)\n"
        "DECODE  64 tok in 1200.00 ms (52.50 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]\n"
        "TOKENS " + ",".join(str(1000 + i) for i in range(64)) + "\n"
        "TEXT sample\n"
    )
    plain_err = real_fmt_err.replace("mtp=3 hnorm_post=1", "mtp=0 hnorm_post=1")
    p_plain = parse_nemochonk_run(plain_out, plain_err, expected_card=0, expected_gen=64, expected_spec=0)
    ck(p_plain["ok"] and abs(p_plain["metrics"]["tok_s"] - 52.50) < 1e-9
       and abs(p_plain["metrics"]["ms_step"] - 1200.0 / 63) < 1e-9 and p_plain["metrics"]["accept_pct"] is None,
       f"plain non-MTP DECODE line parses with ms/step and accept_pct=None (errors={p_plain['errors']})")
    # P1 #9: expected_spec > 0 must NEVER silently fall back to plain DECODE formula or accept steps=0.
    p_spec_no_steps = parse_nemochonk_run(plain_out, synth_err_full, expected_card=0, expected_gen=64, expected_spec=3)
    p_spec_zero_steps = parse_nemochonk_run(synth_out.replace("steps=73", "steps=0"), synth_err_full,
                                          expected_card=0, expected_gen=128, expected_spec=3)
    ck(not p_spec_no_steps["ok"] and p_spec_no_steps["metrics"] is None
       and any("plain fallback forbidden" in e for e in p_spec_no_steps["errors"])
       and not p_spec_zero_steps["ok"] and p_spec_zero_steps["metrics"] is None,
       "P1 #9: expected_spec>0 rejects plain DECODE without steps= and rejects steps=0 (no plain formula fallback)")

    # Sweep0 tau banner check (3-entry expansion semantics: last value repeated).
    sweep_bline = synth_err.replace("mtp_tau_cont=0,0,0,0,0", "mtp_tau_cont=1.8,1.8,0,0,0").replace(
        "mtp_tau_verify=0,0,0,0,0", "mtp_tau_verify=0,0,2.5,2.5,2.5")
    p_sw = parse_nemochonk_run(synth_out, sweep_bline, expected_card=0, expected_gen=128, expected_spec=3,
                               expected_tau_cont=SWEEP0_TAU_CONT, expected_tau_verify=SWEEP0_TAU_VERIFY)
    ck(p_sw["ok"], f"NC10-sweep0 tau env 1.8,1.8,0 / 0,0,2.5 matches repeated-last banner (errors={p_sw['errors']})")

    bad_cases = [
        (synth_err.replace("prewarm=ram", "prewarm=mmap"), "prewarm=mmap rejected"),
        (synth_err.replace("ok=1", "ok=0"), "ram_integrity ok=0 rejected"),
        (synth_err.replace("[nemochonk] card 0:", "[nemochonk] card 1:"), "wrong card banner rejected"),
        (real_fmt_err, "clean reference still ok"),
    ]
    ck(not parse_nemochonk_run(synth_out, bad_cases[0][0], expected_gen=128, expected_spec=3)["ok"]
       and not parse_nemochonk_run(synth_out, bad_cases[1][0], expected_gen=128, expected_spec=3)["ok"]
       and not parse_nemochonk_run(synth_out, bad_cases[2][0], expected_gen=128, expected_spec=3)["ok"],
       "fail-closed parser rejects wrong prewarm, failed RAM integrity, and wrong card")
    ck(not parse_nemochonk_run(synth_out.replace("42.63 tok/s", "10.00 tok/s"), synth_err, expected_gen=128)["ok"],
       "parser rejects inconsistent tok/s vs decode ms")
    no_summary_err = "\n".join(ln for ln in synth_err.splitlines() if not ("expert cache:" in ln and "hit_rate=" in ln)) + "\n"
    ck(not parse_nemochonk_run(synth_out, no_summary_err, expected_gen=128)["ok"],
       "parser rejects missing expert-cache summary line (hit_rate / pcie_h2d_MiB required)")
    ck(not _tau_matches_env([0.0] * 4, "0") and _tau_matches_env([0.0] * nc10.K_MAX_SPEC, "0")
       and not _tau_matches_env([0.0] * (nc10.K_MAX_SPEC + 1), "0"),
       "_tau_matches_env enforces exact K_MAX_SPEC (5) banner tau length")

    # Verify command construction: plain omits --draft and --spec; MTP includes both with exact values.
    c_plain = build_nemochonk_cmd("arcane/build/b70_engine", model="m.gguf", prompt_text="hi", gen=64, spec=0)
    c_mtp = build_nemochonk_cmd("arcane/build/b70_engine", model="m.gguf", prompt_text="hi", gen=64,
                                draft="d.gguf", spec=3)
    ck("--draft" not in c_plain and "--spec" not in c_plain
       and c_mtp[c_mtp.index("--draft") + 1] == "d.gguf" and c_mtp[c_mtp.index("--spec") + 1] == "3"
       and c_mtp[c_mtp.index("--kv") + 1] == "f16" and c_mtp[c_mtp.index("--mode") + 1] == "lossless",
       "plain command omits --draft/--spec (CLI rejects --spec 0) and MTP command passes --draft/--spec 3")
    env_s = build_gate1_env(vram_experts=4096, tau_cont=SWEEP0_TAU_CONT, tau_verify=SWEEP0_TAU_VERIFY, card=0, base_env={})
    ck(env_s["B70_NEMOCHONK_PREWARM"] == "ram" and env_s["B70_NEMOCHONK_RAM_INTEGRITY"] == "1"
       and env_s[VRAM_EXPERTS_ENV] == "4096" and env_s[TAU_CONT_ENV] == SWEEP0_TAU_CONT
       and env_s[TAU_VERIFY_ENV] == SWEEP0_TAU_VERIFY, "Gate 1 env pins prewarm=ram, ram_integrity=1, budget and taus")

    # 3. Gate 1 breakeven math: ratios, carve delta, headroom, drop %, step-time ratios, verdicts.
    ck(round(3.481 / 2.585, 3) == 1.347 and round(3.094 / 2.430, 3) == 1.273
       and abs((3.481 / 2.585) / 1.05 - 1.283) < 0.001 and abs((3.094 / 2.430) / 1.05 - 1.212) < 0.001,
       "H200 pooled ratios 1.347x/1.273x imply <1.283x greedy and <1.212x total-step-time ceilings")
    ck(compute_carved_budget_mib(12000.0, 1280) == 10720 and compute_carved_budget_mib(12000.0, 2048) == 9952
       and compute_carved_budget_mib(1000.0, 2048) == 0, "carved expert-cache budget = max(0, auto_mib - carve)")
    bz = compute_step_time_breakeven(h200_base_tok_s=2.585, h200_pooled_tok_s=3.481,
                                     max_total_step_time_ratio=1.283, carved_ms_step=22.0, baseline_ms_step=20.0)
    ck(abs(bz["carved_step_time_ratio"] - 1.1) < 1e-12
       and abs(bz["max_external_drafter_overhead_ratio_over_carved"] - 1.283 / 1.1) < 1e-12
       and abs(bz["min_external_drafter_speedup_for_5pct"] - 1.155) < 1e-12,
       "step-time breakeven computes remaining external-drafter overhead budget and required speedup")

    def fake_auto_row(arm: str, spec: int, vram: float = 30000.0) -> dict[str, Any]:
        tps = {0: 30.0, 1: 36.0, 3: 40.0}[spec]
        return {"arm": arm, "budget_kind": "auto", "carve_mib": 0, "ok": True,
                "tokens_sha256": "sha_parity_ok_723", "metrics": {
                    "tok_s": tps, "ms_step": 1000.0 / (tps / 1.5), "accept_a": 100, "accept_b": 200, "accept_pct": 50.0,
                    "hit_rate_pct": 88.0, "pcie_h2d_MiB": 1000.0, "expert_cache_mib": 12000.0, "vram_used_mib": vram,
                }}

    def fake_carved_row(arm: str, carve: int, ms_ratio: float, tps_ratio: float = 0.95) -> dict[str, Any]:
        base_tps = 40.0 if arm != "plain" else 30.0
        base_ms = 1000.0 / (base_tps / 1.5)
        return {"arm": arm, "budget_kind": "carved", "carve_mib": carve, "ok": True,
                "tokens_sha256": "sha_parity_ok_723", "metrics": {
                    "tok_s": base_tps * tps_ratio, "ms_step": base_ms * ms_ratio, "accept_a": 90, "accept_b": 190,
                    "accept_pct": 47.0, "hit_rate_pct": 80.0, "pcie_h2d_MiB": 1450.0,
                    "expert_cache_mib": max(0.0, 12000.0 - carve), "vram_used_mib": 30000.0 - carve,
                }}

    auto_rows_ok = [fake_auto_row(ARM_PLAIN, 0), fake_auto_row(ARM_MTP1, 1),
                    fake_auto_row(ARM_MTP3, 3), fake_auto_row(ARM_SWEEP0, 3)]

    def mk_carved_with_ratios(r1: float, r2: float) -> list[dict[str, Any]]:
        out = []
        for carve in (1280, 2048):
            out.append(fake_carved_row(ARM_MTP3, carve, r1))
            out.append(fake_carved_row(ARM_SWEEP0, carve, r2))
        return out

    e_admit = compute_prompt_economics(auto_rows_ok, mk_carved_with_ratios(1.05, 1.10), [1280, 2048])
    ck(e_admit["verdict"] == "ADMIT" and e_admit["vram_headroom_mib"] == 2656.0 and e_admit["vram_headroom_vs_drafter_ok"]
       and e_admit["carves"][0]["arms"][ARM_MTP3]["tok_s_drop_pct"] > 0
       and abs(e_admit["carves"][0]["arms"][ARM_MTP3]["extra_pcie_h2d_MiB"] - 450.0) < 1e-9,
       "compute_prompt_economics ADMIT on small carve ratios, headroom 2656>=1040, exact drop/extra PCIe math")

    e_hold = compute_prompt_economics(auto_rows_ok, mk_carved_with_ratios(1.24, 1.23), [1280, 2048])
    ck(e_hold["verdict"] == "HOLD" and e_hold["carves"][0]["greedy_ok"] and not e_hold["carves"][0]["budget_ok"],
       "verdict HOLD when carve clears <1.283 greedy but exceeds <1.212 sampled")

    e_rej = compute_prompt_economics(auto_rows_ok, mk_carved_with_ratios(1.35, 1.32), [1280, 2048])
    ck(e_rej["verdict"] == "REJECT", "verdict REJECT when all carve ratios exceed <1.283 greedy ceiling")

    e_vram_rej = compute_prompt_economics(
        [fake_auto_row(ARM_PLAIN, 0, vram=32000.0), fake_auto_row(ARM_MTP1, 1, vram=32000.0),
         fake_auto_row(ARM_MTP3, 3, vram=32000.0), fake_auto_row(ARM_SWEEP0, 3, vram=32000.0)],
        mk_carved_with_ratios(1.02, 1.03), [1280, 2048])
    ck(e_vram_rej["verdict"] == "REJECT" and e_vram_rej["vram_headroom_mib"] == 656.0
       and not e_vram_rej["vram_headroom_vs_drafter_ok"], "headroom check 32656-32000=656 < 1040 -> REJECT")

    bad_auto = list(auto_rows_ok)
    bad_auto[-1] = dict(bad_auto[-1], ok=False, metrics=None)
    e_inc = compute_prompt_economics(bad_auto, mk_carved_with_ratios(1.01, 1.02), [1280, 2048])
    ck(e_inc["verdict"] == "HOLD" and not e_inc["data_complete"], "incomplete/failed measurement set yields HOLD (never ADMIT)")

    over_cache = mk_carved_with_ratios(1.01, 1.01)
    for r in over_cache:
        r["metrics"]["expert_cache_mib"] = 12000.0 - r["carve_mib"] + 5.0
    e_cache = compute_prompt_economics(auto_rows_ok, over_cache, [1280, 2048])
    ck(e_cache["verdict"] != "ADMIT" and all(not c["budget_ok"] for c in e_cache["carves"])
       and not any(c["greedy_ok"] for c in e_cache["carves"]),
       "observed expert cache exceeding budget_mib + 1.0 clears neither greedy nor budget and never ADMITs")
    e_sneak = compute_prompt_economics(auto_rows_ok, mk_carved_with_ratios(1.2828, 1.01), [1280, 2048])
    ck(abs(MAX_TOTAL_STEP_TIME_RATIO_GREEDY - (3.481 / 2.585) / 1.05) < 1e-12
       and not e_sneak["carves"][0]["greedy_ok"] and e_sneak["verdict"] != "ADMIT",
       "exact greedy step-time ceiling (R/1.05) rejects ms ratio 1.2828 (< 5% net speedup)")
    v_hold_none, reasons_none = decide_gate1_verdict(
        data_complete=True, vram_headroom_ok=None,
        budget_results=[{"carve_mib": 1280, "greedy_ok": True, "budget_ok": True}],
    )
    ck(v_hold_none == "HOLD" and any("missing VRAM headroom banner" in r for r in reasons_none),
       "missing VRAM headroom (vram_headroom_ok=None) yields HOLD with missing-banner reason, never REJECT/ADMIT")

    # P1 #10(a): per-prompt exact tokens_sha256 parity across ALL arms/carves.
    par_auto = [fake_auto_row(a, s) for a, s in ((ARM_PLAIN, 0), (ARM_MTP1, 1), (ARM_MTP3, 3), (ARM_SWEEP0, 3))]
    par_carved = mk_carved_with_ratios(1.05, 1.05)
    par_carved[3]["tokens_sha256"] = "sha_DIFFERENT_999"
    e_par_diff = compute_prompt_economics(par_auto, par_carved, [1280, 2048])
    par_carved_missing = mk_carved_with_ratios(1.05, 1.05)
    par_carved_missing[1]["tokens_sha256"] = None
    e_par_none = compute_prompt_economics(par_auto, par_carved_missing, [1280, 2048])
    ck(e_admit["tokens_parity_ok"] and e_admit["tokens_sha256"] == "sha_parity_ok_723"
       and e_par_diff["verdict"] == "HOLD" and not e_par_diff["data_complete"] and not e_par_diff["tokens_parity_ok"]
       and e_par_none["verdict"] == "HOLD" and not e_par_none["tokens_parity_ok"],
       "P1 #10(a): mismatched or missing tokens_sha256 across arms/carves blocks ADMIT (HOLD, data_complete=False)")

    # P1 #10(b): finite positive vram_used_mib on ALL 4 auto arms.
    for bad_vram in (None, 0.0, -100.0, float("nan")):
        av = [fake_auto_row(a, s) for a, s in ((ARM_PLAIN, 0), (ARM_MTP1, 1), (ARM_MTP3, 3), (ARM_SWEEP0, 3))]
        av[1]["metrics"]["vram_used_mib"] = bad_vram
        ev = compute_prompt_economics(av, mk_carved_with_ratios(1.05, 1.05), [1280, 2048])
        if not (ev["verdict"] == "HOLD" and not ev["data_complete"] and not ev["vram_auto_all_positive"]
                and ev["vram_headroom_vs_drafter_ok"] is None):
            ck(False, f"P1 #10(b): non-positive/non-finite auto vram_used_mib={bad_vram!r} must fail closed")
            break
    else:
        ck(True, "P1 #10(b): None / 0 / negative / NaN vram_used_mib on any of 4 auto arms -> HOLD & vram_headroom_ok=None")

    # P1 #10(c): strictly positive observed carved cache (obs_cache > 0) within budget.
    zero_cache = mk_carved_with_ratios(1.01, 1.01)
    for idx_z, zr in enumerate(zero_cache):
        zr["metrics"]["expert_cache_mib"] = 0.0 if idx_z % 2 == 0 else -3.0
    e_zero_cache = compute_prompt_economics(auto_rows_ok, zero_cache, [1280, 2048])
    ck(e_zero_cache["verdict"] != "ADMIT" and not e_zero_cache["data_complete"]
       and all(not a["observed_within_budget"] and not a["clears_greedy"] for c in e_zero_cache["carves"] for a in c["arms"].values()),
       "P1 #10(c): observed carved cache == 0 or negative is not within budget and never clears greedy/budget")

    # P1 #11: multi-prompt admission intersects qualifying carve budgets across ALL prompts.
    def mk_per_carve_carved(r_by_carve: dict[int, float]) -> list[dict[str, Any]]:
        out = []
        for carve in (1280, 2048):
            r = r_by_carve[carve]
            out.append(fake_carved_row(ARM_MTP3, carve, r))
            out.append(fake_carved_row(ARM_SWEEP0, carve, r))
        return out

    e_only_1280 = compute_prompt_economics(auto_rows_ok, mk_per_carve_carved({1280: 1.05, 2048: 1.40}), [1280, 2048])
    e_only_2048 = compute_prompt_economics(auto_rows_ok, mk_per_carve_carved({1280: 1.40, 2048: 1.05}), [1280, 2048])
    v_disjoint, r_disjoint = combine_prompt_economics([e_only_1280, e_only_2048])
    v_overlap, _ = combine_prompt_economics([e_only_1280, e_only_1280])
    e_hold_1280 = compute_prompt_economics(auto_rows_ok, mk_per_carve_carved({1280: 1.24, 2048: 1.40}), [1280, 2048])
    v_disjoint_greedy, _ = combine_prompt_economics([e_hold_1280, e_only_2048])
    ck(e_only_1280["verdict"] == "ADMIT" and e_only_2048["verdict"] == "ADMIT"
       and v_disjoint == "HOLD" and any("disjoint" in r for r in r_disjoint)
       and v_overlap == "ADMIT" and v_disjoint_greedy != "ADMIT",
       "P1 #11: individually ADMIT prompts with disjoint budgets (1280 vs 2048) combine to HOLD, never ADMIT")

    # 4. Bounded subprocess + fault tally (CPU-only, zero journalctl).
    with tempfile.TemporaryDirectory(prefix="nc723_proc_") as td:
        tdp = Path(td)
        ok_script = tdp / "fake_ok.py"
        ok_script.write_text(
            "import sys\n"
            "print('DECODE  8 tok in 100.00 ms (70.00 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]')\n"
            "print('TOKENS ' + ','.join(str(100+i) for i in range(8)))\n"
            "sys.stdout.flush()\n"
            "sys.stderr.write('[nemochonk] card 0: 28.00 GiB on the card, staging (191 MiB) ram_integrity=1 mtp=0\\n')\n"
            "sys.stderr.write('[nemochonk] ram_integrity: experts=1 ok=1\\n')\n"
            "sys.stderr.write('[nemochonk] expert cache: 1024 MiB, 10.0% of the experts, advise=1 prewarm=ram\\n')\n"
            f"sys.stderr.write({nc10.REAL_SUMMARY_LINE!r} + '\\n')\n"
            "sys.stderr.flush()\n",
            encoding="utf-8",
        )
        rc_out = run_one_shot_bounded([sys.executable, "-B", str(ok_script)], {}, tdp, "ok_run",
                                      timeout_s=10.0, expected_gen=8, expected_spec=0)
        ck(rc_out["ok"] and not rc_out["unreaped"] and rc_out["rc"] == 0
           and abs(rc_out["metrics"]["tok_s"] - 70.0) < 1e-6,
           f"run_one_shot_bounded executes and reaps clean child (errors={rc_out['errors']})")

        sleep_script = tdp / "sleep.py"
        sleep_script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        t_s = time.monotonic()
        rc_to = run_one_shot_bounded([sys.executable, "-B", str(sleep_script)], {}, tdp, "to_run", timeout_s=0.3)
        ck(rc_to["timed_out"] and not rc_to["unreaped"] and rc_to["errors"] and (time.monotonic() - t_s) < 20.0,
           "run_one_shot_bounded reaps timed-out child via bounded reap with 0 orphans")

        partial_script = tdp / "partial_stdout.py"
        partial_script.write_text(
            "import time, sys\n"
            "sys.stdout.write('Z' * 524288 + '\\nPARTIAL_STDOUT_MARKER_723\\n')\n"
            "sys.stdout.flush()\ntime.sleep(60)\n", encoding="utf-8")
        rc_part = run_one_shot_bounded([sys.executable, "-B", str(partial_script)], {}, tdp, "to_partial", timeout_s=0.4)
        part_txt = (tdp / "to_partial.stdout.log").read_text(encoding="utf-8")
        ck("PARTIAL_STDOUT_MARKER_723" in part_txt and len(part_txt) >= 524288 and not rc_part["unreaped"],
           "P2 #7: 512 KiB + marker from timed-out child spooled directly to file, fully captured and reaped")

        # P2 #7: stdout far larger than a 64 KiB pipe buffer never blocks the child and is captured in full.
        big_out_script = tdp / "big_stdout.py"
        big_out_script.write_text(
            "import sys\nsys.stdout.write('B' * (2 * 1024 * 1024) + '\\nBIG_STDOUT_END_723\\n')\nsys.stdout.flush()\n",
            encoding="utf-8")
        rc_big = run_one_shot_bounded([sys.executable, "-B", str(big_out_script)], {}, tdp, "big_stdout", timeout_s=10.0)
        big_bytes = (tdp / "big_stdout.stdout.log").read_bytes()
        ck(rc_big["rc"] == 0 and not rc_big["timed_out"] and not rc_big["unreaped"]
           and len(big_bytes) == 2 * 1024 * 1024 + len(b"\nBIG_STDOUT_END_723\n")
           and big_bytes.endswith(b"BIG_STDOUT_END_723\n"),
           "P2 #7: 2 MiB stdout (> pipe capacity) never deadlocks child and is byte-exact spooled to log file")

        # P1 #12: bounded poll loop checks journal fault status DURING execution and aborts/reaps early.
        class _LiveFaultJournal:
            def since_cursor(self) -> list[str]:
                return ["Fault response: simulated live GPU fault"]

        class _RaisingJournal:
            def since_cursor(self) -> list[str]:
                raise RuntimeError("simulated journal read exception")

        t_jf = time.monotonic()
        r_jfault = run_one_shot_bounded([sys.executable, "-B", str(sleep_script)], {}, tdp, "jfault_run",
                                       timeout_s=15.0, journal=_LiveFaultJournal(), fault_poll_interval_s=0.05)
        dt_jf = time.monotonic() - t_jf
        r_jexc = run_one_shot_bounded([sys.executable, "-B", str(sleep_script)], {}, tdp, "jexc_run",
                                      timeout_s=15.0, journal=_RaisingJournal(), fault_poll_interval_s=0.05)
        ck(r_jfault["journal_aborted"] and not r_jfault["timed_out"] and not r_jfault["ok"]
           and not r_jfault["unreaped"] and dt_jf < 8.0 and r_jfault["errors"]
           and r_jexc["journal_aborted"] and not r_jexc["ok"] and not r_jexc["unreaped"]
           and any("journal fault-poll exception" in e for e in r_jexc["errors"]),
           f"P1 #12: journal fault or journal exception during child execution aborts & reaps early ({dt_jf:.2f}s)")

        orig_jrun = p0._journal_run
        p0._journal_run = lambda *a, **k: (_ for _ in ()).throw(AssertionError("journalctl touched in self-test"))  # type: ignore[assignment]
        try:
            tally = p0.collect_fault_tally(p0.FaultJournal(fake=True), tdp, ["ok_run", "to_run"])
            rc_clean_j = run_one_shot_bounded(
                [sys.executable, "-B", str(ok_script)], {}, tdp, "ok_with_journal",
                timeout_s=10.0, expected_gen=8, expected_spec=0, journal=p0.FaultJournal(fake=True),
            )
        finally:
            p0._journal_run = orig_jrun  # type: ignore[assignment]
        ck(tally["faults_clean"] and tally["total_new_gpu_faults"] == 0 and rc_clean_j["ok"],
           "collect_fault_tally and journal-polling runner report clean on clean CPU stubs without touching journalctl")

    # 5. Receipt writer and --metadata-only mode (pure CPU, no journalctl).
    with tempfile.TemporaryDirectory(prefix="nc723_rcpt_") as td:
        tdp = Path(td)
        mini = tdp / "M-00001-of-00002.gguf"
        write_synthetic_gguf(mini, block_count=40, layer_indices=range(40))
        m_args = build_parser().parse_args(["--metadata-only", "--model", str(mini), "--out-dir", str(tdp / "mo_out")])
        rc_m, rec_m = run_metadata_only(m_args)
        jf = tdp / "mo_out" / "nemochonk_723_gate1_receipt.json"
        mf = tdp / "mo_out" / "nemochonk_723_gate1_receipt.md"
        j_txt = jf.read_text(encoding="utf-8")
        m_txt = mf.read_text(encoding="utf-8")
        ck(rc_m == 0 and rec_m["overall_ok"] and json.loads(j_txt)["gate2_readout_oracle_required"] is True
           and "readout_oracle" in m_txt and "block_count" in m_txt and rec_m["TOTAL_NEW_GPU_FAULTS"] == 0,
           "--metadata-only writes JSON + Markdown receipts and sets TOTAL_NEW_GPU_FAULTS=0 without GPU/journal")

        import contextlib
        import io

        class _BrokenJournal:
            def since_cursor(self) -> None:
                return None

        j_args = build_parser().parse_args([
            "--model", str(mini), "--draft", str(mini), "--binary", str(mini),
            "--out-dir", str(tdp / "bad_j_out"), "--prompts", "long_p1024,golden_france",
        ])
        with contextlib.redirect_stdout(io.StringIO()):
            rc_j, rec_j = run_live(j_args, journal=_BrokenJournal())
        ck(rc_j == 1 and rec_j["aborted"] is True and rec_j["gate1_verdict"] == "HOLD"
           and rec_j["journal_ok"] is False and rec_j["faults_clean"] is False
           and rec_j["TOTAL_NEW_GPU_FAULTS"] == -1 and rec_j["runs"] == [] and rec_j["overall_ok"] is False,
           "preflight journal failure reports journal_ok=False, faults_clean=False, faults=-1, verdict=HOLD, no launches")

        class _MemJournal:
            def __init__(self, *, raise_exc: bool = False, fault_from_call: int | None = None):
                self.calls = 0
                self.raise_exc = raise_exc
                self.fault_from_call = fault_from_call

            def since_cursor(self) -> list[str]:
                self.calls += 1
                if self.raise_exc:
                    raise RuntimeError("simulated preflight journal read exception")
                if self.fault_from_call is not None and self.calls >= self.fault_from_call:
                    return ["Fault response: simulated late GPU fault"]
                return []

        orig_jrun2 = p0._journal_run
        orig_fj_cls = p0.FaultJournal
        orig_r1s = globals()["run_one_shot_bounded"]
        p0._journal_run = lambda *a, **k: (_ for _ in ()).throw(AssertionError("journalctl touched in run_live self-test"))  # type: ignore[assignment]
        try:
            # P2 #8(a): journal constructor exception never fabricates clean journal / 0 faults.
            def _exploding_fj(*a: Any, **k: Any) -> Any:
                raise RuntimeError("simulated journal constructor exception")

            p0.FaultJournal = _exploding_fj  # type: ignore[assignment]
            args_ctor = build_parser().parse_args([
                "--model", str(mini), "--draft", str(mini), "--binary", str(mini),
                "--out-dir", str(tdp / "ctor_j_out"), "--prompts", "long_p1024",
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                rc_ctor, rec_ctor = run_live(args_ctor, journal=None)
            p0.FaultJournal = orig_fj_cls  # type: ignore[assignment]
            ck(rc_ctor == 1 and rec_ctor["journal_ok"] is False and rec_ctor["faults_clean"] is False
               and rec_ctor["TOTAL_NEW_GPU_FAULTS"] == -1 and rec_ctor["total_new_gpu_faults"] == -1
               and rec_ctor["runs"] == [] and rec_ctor["gate1_verdict"] == "HOLD" and rec_ctor["overall_ok"] is False,
               "P2 #8: journal constructor exception keeps journal_ok=False, faults_clean=False, TOTAL_NEW_GPU_FAULTS=-1")

            # P2 #8(b): failure BEFORE journal construction (missing model file) also leaves journal unverified.
            fj_created = []
            p0.FaultJournal = lambda *a, **k: fj_created.append(1) or _MemJournal()  # type: ignore[assignment]
            args_early = build_parser().parse_args([
                "--model", str(tdp / "missing_model.gguf"), "--draft", str(mini), "--binary", str(mini),
                "--out-dir", str(tdp / "early_out"), "--prompts", "long_p1024",
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                rc_early, rec_early = run_live(args_early, journal=None)
            p0.FaultJournal = orig_fj_cls  # type: ignore[assignment]
            ck(rc_early == 1 and fj_created == [] and rec_early["journal_ok"] is False
               and rec_early["faults_clean"] is False and rec_early["TOTAL_NEW_GPU_FAULTS"] == -1
               and rec_early["runs"] == [] and rec_early["gate1_verdict"] == "HOLD",
               "P2 #8: pre-journal exception (missing model before cursor) reports faults=-1/clean=False/journal_ok=False")

            # P2 #8(c): preflight since_cursor() exception fails closed with unverified journal status.
            args_exc = build_parser().parse_args([
                "--model", str(mini), "--draft", str(mini), "--binary", str(mini),
                "--out-dir", str(tdp / "exc_j_out"), "--prompts", "long_p1024",
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                rc_exc, rec_exc = run_live(args_exc, journal=_MemJournal(raise_exc=True))
            ck(rc_exc == 1 and rec_exc["journal_ok"] is False and rec_exc["faults_clean"] is False
               and rec_exc["TOTAL_NEW_GPU_FAULTS"] == -1 and rec_exc["runs"] == [],
               "P2 #8: preflight since_cursor() exception reports journal_ok=False, faults_clean=False, faults=-1")

            # Stubbed run_one_shot_bounded for run_live campaign admission/abort/integrity tests (CPU only).
            def _make_live_stub(state: dict[str, Any]):
                def _stub(cmd: list[str], env: dict[str, str], out_dir: Path, tag: str, **kw: Any) -> dict[str, Any]:
                    state["launched"].append(tag)
                    n_launched = len(state["launched"])
                    mode = state["mode"]
                    cm = re.search(r"_carve(\d+)_", tag)
                    carve = int(cm.group(1)) if cm else 0
                    budget_env = env.get(VRAM_EXPERTS_ENV, "auto")
                    to = (mode == "timeout_stage1" and n_launched == 1) or (
                        mode == "timeout_carved_stage" and budget_env != "auto"
                    )
                    if to:
                        # Cleanly reaped timed-out process: unreaped=False, rc=0, timed_out=True.
                        return {
                            "tag": tag, "cmd": cmd, "rc": 0, "timed_out": True, "journal_aborted": False,
                            "unreaped": False, "wall_s": 0.1, "ok": False, "errors": ["subprocess timed out"],
                            "metrics": None, "banner": {}, "tokens_count": None, "tokens_sha256": None,
                            "stdout_file": f"{tag}.stdout.log", "stderr_file": f"{tag}.stderr.log",
                        }
                    if budget_env == "auto":
                        ms_step = 35.0 if kw.get("expected_spec", 0) == 0 else 30.0
                        expert_mib = 22682.0
                    else:
                        ms_step = 31.0
                        if mode == "disjoint_prompts":
                            is_p1 = "long_p1024" in tag
                            want_1280 = (carve == 1280)
                            good_here = (is_p1 and want_1280) or ((not is_p1) and (not want_1280))
                            ms_step = 31.0 if good_here else 42.0
                        expert_mib = 22682.0 - carve
                        if mode == "over_budget":
                            expert_mib = (22682.0 - carve) + 10.0
                    sha = "sha_live_parity_723"
                    if mode == "token_mismatch" and n_launched == 3:
                        sha = "sha_live_MISMATCH_777"
                    metrics = {
                        "tok_s": 1000.0 * 1.5 / ms_step, "ms_step": ms_step, "steps": 41,
                        "expert_cache_mib": expert_mib, "vram_used_mib": 28000.0,
                        "hit_rate_pct": 88.0, "pcie_h2d_MiB": 12000.0,
                    }
                    return {
                        "tag": tag, "cmd": cmd, "rc": 0, "timed_out": False, "journal_aborted": False,
                        "unreaped": False, "wall_s": 0.1, "ok": True, "errors": [], "metrics": metrics, "banner": {},
                        "tokens_count": 64, "tokens_sha256": sha,
                        "stdout_file": f"{tag}.stdout.log", "stderr_file": f"{tag}.stderr.log",
                    }
                return _stub

            def _live_case(name: str, mode: str, prompts: str, j: Any) -> tuple[int, dict[str, Any], str, list[str]]:
                st: dict[str, Any] = {"mode": mode, "launched": []}
                globals()["run_one_shot_bounded"] = _make_live_stub(st)
                cargs = build_parser().parse_args([
                    "--model", str(mini), "--draft", str(mini), "--binary", str(mini),
                    "--out-dir", str(tdp / f"live_{name}"), "--prompts", prompts,
                ])
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_c, rec_c = run_live(cargs, journal=j)
                globals()["run_one_shot_bounded"] = orig_r1s
                return rc_c, rec_c, buf.getvalue(), st["launched"]

            # Clean 2-prompt baseline -> ADMIT, FINAL_PASS=1, integrity True.
            rc_ok2, rec_ok2, out_ok2, launched_ok2 = _live_case("clean2", "clean", "long_p1024,golden_france", _MemJournal())
            ck(rc_ok2 == 0 and rec_ok2["gate1_verdict"] == "ADMIT" and rec_ok2["measurement_integrity_ok"] is True
               and rec_ok2["overall_ok"] is True and len(launched_ok2) == 16
               and all(e["data_complete"] for e in rec_ok2["gate1_economics_by_prompt"].values())
               and "GATE1_VERDICT=ADMIT" in out_ok2 and "FINAL_PASS=1" in out_ok2,
               "run_live clean 2-prompt stub campaign ADMITs with FINAL_PASS=1 and all data_complete=True")

            # P1 #11 end-to-end in run_live: disjoint qualifying budgets 1280 vs 2048 across 2 prompts -> HOLD.
            rc_dj, rec_dj, out_dj, _ = _live_case("disjoint", "disjoint_prompts", "long_p1024,golden_france", _MemJournal())
            ck(rec_dj["gate1_economics_by_prompt"]["long_p1024"]["verdict"] == "ADMIT"
               and rec_dj["gate1_economics_by_prompt"]["golden_france"]["verdict"] == "ADMIT"
               and rec_dj["gate1_verdict"] == "HOLD" and "GATE1_VERDICT=HOLD" in out_dj and "GATE1_VERDICT=ADMIT" not in out_dj,
               "P1 #11 run_live: 2 prompts individually ADMIT on 1280 vs 2048 never emit campaign ADMIT (HOLD)")

            # P1 #12: timeout on stage 1 (reaped cleanly, unreaped=False) aborts campaign before stage 2.
            rc_t1, rec_t1, out_t1, launched_t1 = _live_case("to_s1", "timeout_stage1", "long_p1024,golden_france", _MemJournal())
            ck(rc_t1 == 1 and len(launched_t1) == 1 and len(rec_t1["runs"]) == 1
               and rec_t1["runs"][0]["timed_out"] is True and rec_t1["runs"][0]["unreaped"] is False
               and rec_t1["aborted"] is True and rec_t1["gate1_verdict"] == "HOLD"
               and rec_t1["measurement_integrity_ok"] is False and rec_t1["overall_ok"] is False
               and "FINAL_PASS=0" in out_t1 and "FINAL_PASS=1" not in out_t1,
               "P1 #12 run_live: cleanly-reaped stage-1 timeout aborts immediately after stage 1 (0 later stages launched)")

            # P1 #12: timeout on first carved stage also aborts without launching remaining carved stages.
            rc_tc, rec_tc, _, launched_tc = _live_case("to_carve", "timeout_carved_stage", "long_p1024", _MemJournal())
            ck(rc_tc == 1 and len(launched_tc) == 5 and rec_tc["aborted"] is True and rec_tc["gate1_verdict"] == "HOLD"
               and rec_tc["overall_ok"] is False,
               "P1 #12 run_live: carved-stage timeout after 4 auto + 1 carved runs launches no further carved stages")

            # P1 #13: LATE journal fault after all stage tallies -> measurement_integrity_ok=False -> HOLD + FINAL_PASS=0.
            # Calls: 1 preflight + 8 post-run tallies = 9 clean; 10th (final tally) sees the late fault.
            rc_lf, rec_lf, out_lf, _ = _live_case("late_fault", "clean", "long_p1024", _MemJournal(fault_from_call=10))
            ck(rc_lf == 1 and rec_lf["aborted"] is False
               and rec_lf["gate1_economics_by_prompt"]["long_p1024"]["verdict"] == "ADMIT"
               and rec_lf["gate1_verdict"] == "HOLD" and rec_lf["measurement_integrity_ok"] is False
               and rec_lf["overall_ok"] is False and rec_lf["faults_clean"] is False and rec_lf["TOTAL_NEW_GPU_FAULTS"] == 1
               and "GATE1_VERDICT=HOLD" in out_lf and "GATE1_VERDICT=ADMIT" not in out_lf
               and "FINAL_PASS=0" in out_lf and "FINAL_PASS=1" not in out_lf,
               "P1 #13: late fault after clean runs forces gate1_verdict=HOLD, integrity=False, FINAL_PASS=0 (no ADMIT+FAIL)")

            # P1 #13 + P1 #10: over-budget carved cache (all rows ok=True) -> data_complete=False -> HOLD + FINAL_PASS=0.
            rc_ob, rec_ob, out_ob, _ = _live_case("over_budget", "over_budget", "long_p1024", _MemJournal())
            ck(rc_ob == 1 and rec_ob["aborted"] is False and all(r["ok"] for r in rec_ob["runs"])
               and rec_ob["gate1_economics_by_prompt"]["long_p1024"]["data_complete"] is False
               and rec_ob["gate1_verdict"] == "HOLD" and rec_ob["measurement_integrity_ok"] is False
               and rec_ob["overall_ok"] is False and "FINAL_PASS=0" in out_ob and "FINAL_PASS=1" not in out_ob,
               "P1 #13: over-budget carve (data_complete=False, runs ok) yields HOLD + integrity=False + FINAL_PASS=0")

            # P1 #13 + P1 #10(a): token mismatch across one arm -> data_complete=False -> HOLD + FINAL_PASS=0.
            rc_tm, rec_tm, out_tm, _ = _live_case("tok_mm", "token_mismatch", "long_p1024", _MemJournal())
            ck(rc_tm == 1 and rec_tm["gate1_economics_by_prompt"]["long_p1024"]["tokens_parity_ok"] is False
               and rec_tm["gate1_economics_by_prompt"]["long_p1024"]["data_complete"] is False
               and rec_tm["gate1_verdict"] == "HOLD" and rec_tm["measurement_integrity_ok"] is False
               and "FINAL_PASS=0" in out_tm and "FINAL_PASS=1" not in out_tm,
               "P1 #13: per-prompt token parity failure flows into measurement_integrity_ok=False -> HOLD + FINAL_PASS=0")
        finally:
            p0._journal_run = orig_jrun2  # type: ignore[assignment]
            p0.FaultJournal = orig_fj_cls  # type: ignore[assignment]
            globals()["run_one_shot_bounded"] = orig_r1s

    print(f"SELF-TEST {'PASS' if not failures else 'FAIL'}: {checks - len(failures)}/{checks} checks passed")
    return 0 if not failures else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="b70_engine binary (default %(default)s)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="NemoChonk target GGUF shard 1")
    ap.add_argument("--draft", default=DEFAULT_DRAFT, help="NemoChonk blk.40 MTP draft GGUF")
    ap.add_argument("--card", type=int, default=DEFAULT_CARD)
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    ap.add_argument("--kv", default=DEFAULT_KV)
    ap.add_argument("--carve-mib", default=DEFAULT_CARVE_MIB,
                    help="comma-separated MiB budgets reserved for external drafter+taps (default %(default)s)")
    ap.add_argument("--gen-tokens", type=int, default=DEFAULT_GEN_TOKENS)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--metadata-only", action="store_true",
                    help="run Gate 2 pure-CPU GGUF metadata audit only (no GPU, no journalctl)")
    ap.add_argument("--self-test", action="store_true", help="strictly CPU-only self-test (no GPU, no journalctl)")
    # Extra optional operational knobs (defaults preserve requested behavior).
    ap.add_argument("--timeout", type=float, default=1800.0, help="per-run subprocess timeout seconds")
    ap.add_argument("--prompts", default=DEFAULT_PROMPTS, help=f"prompt ids from nc10 (default {DEFAULT_PROMPTS})")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.metadata_only:
        rc, _ = run_metadata_only(args)
        return rc
    rc, _ = run_live(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
