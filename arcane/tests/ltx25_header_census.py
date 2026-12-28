#!/usr/bin/env python3
"""Header-only safetensors census for the five LTX 2.5 model components.

Reads ONLY the 8-byte little-endian header length and the JSON header via seek.
Tensor weight payloads are never loaded into RAM during census (only 16 MiB
streaming chunks are read when --verify-sha256 or --extract-tokenizer is used).
Pure Python stdlib; safe on 15 GiB hosts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

MAX_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB hard cap before any header read
SHA256_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming chunk
MAX_I64 = (1 << 63) - 1
MAX_TOKENIZER_BYTES = 128 * 1024 * 1024  # 128 MiB hard cap on extracted tokenizer_json bytes
MAX_TEST_PROMPT_BYTES = 16 * 1024 * 1024  # 16 MiB hard cap on --test-prompt-json fixture size

DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "BF16": 2,
    "F16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

MODEL_FILES: Dict[str, str] = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "upscaler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    "video_vae": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
}

TEXT_ENCODER_REL = MODEL_FILES["text_encoder"]

BLOCK_RE = re.compile(r"(?:^|\.)(?:transformer_blocks|blocks)\.(\d+)\.")
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

# Skippable non-text encoders/projectors in Gemma-4 LTX checkpoints. Deliberately
# specific so text_embedding_projection.audio_aggregate_embed is NEVER skipped.
VISION_SKIP_TOKENS = ("vision_model", "vision_tower", "multi_modal_projector", "mm_projector", "visual.")
AUDIO_SKIP_TOKENS = ("audio_projector", "audio_tower", "audio_encoder.")


class CensusError(Exception):
    """Fail-closed census or verification error."""


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r} not allowed")


def _no_duplicate_keys(pairs: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def strict_json_loads(text: str, context: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise CensusError(f"invalid JSON in {context}: {exc}") from exc


def _paths_alias(a: Path, b: Path) -> bool:
    """True when two paths name the same canonical file (resolving symlinks and hardlinks)."""
    try:
        if os.path.samefile(a, b):
            return True
    except OSError:
        pass
    try:
        return a.resolve(strict=False) == b.resolve(strict=False)
    except OSError:
        return a.absolute() == b.absolute()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file_streaming(path: Path, chunk_bytes: int = SHA256_CHUNK_BYTES) -> Tuple[str, int]:
    """Stream a file in bounded chunks; returns (hex_digest, total_bytes_read)."""
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(path.parent), prefix=path.name + ".tmp.", delete=False
        ) as tf:
            tmp_name = tf.name
            tf.write(data)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
        dir_fd = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def read_safetensors_header(path: Path) -> Dict[str, Any]:
    """Read and strictly validate a safetensors header using seek-only I/O.

    Returns header metadata, validated tensor records, and data-section layout.
    Never reads any tensor weight bytes.
    """
    if not path.is_file():
        raise CensusError(f"not a regular file: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise CensusError(f"file too small for 8-byte safetensors header ({file_size} bytes): {path}")

    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise CensusError(f"truncated 8-byte header length prefix: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0:
            raise CensusError(f"header_len == 0 rejected: {path}")
        if header_len > MAX_HEADER_BYTES:
            raise CensusError(
                f"header_len {header_len} exceeds {MAX_HEADER_BYTES} (256 MiB) cap: {path}"
            )
        if 8 + header_len > file_size:
            raise CensusError(
                f"truncated header: header_len={header_len} but file_size={file_size}: {path}"
            )
        f.seek(8, os.SEEK_SET)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise CensusError(f"short header read ({len(header_bytes)}/{header_len}): {path}")

    try:
        header_text = header_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise CensusError(f"safetensors header is not valid UTF-8 ({exc}): {path}") from exc

    header_obj = strict_json_loads(header_text, str(path))
    if not isinstance(header_obj, dict):
        raise CensusError(f"safetensors header root is not a JSON object: {path}")

    metadata: Dict[str, str] = {}
    if "__metadata__" in header_obj:
        raw_metadata = header_obj.pop("__metadata__")
        if not isinstance(raw_metadata, dict):
            raise CensusError(f"__metadata__ must be a JSON object: {path}")
        for mk, mv in raw_metadata.items():
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise CensusError(f"__metadata__ values must be strings (bad value for {mk!r}) in {path}")
        metadata = dict(raw_metadata)

    data_region_bytes = file_size - 8 - header_len
    tensors: List[Dict[str, Any]] = []
    intervals: List[Tuple[int, int, str]] = []

    for key, spec in header_obj.items():
        if not isinstance(key, str) or not key:
            raise CensusError(f"invalid empty/non-string tensor key in {path}")
        if not isinstance(spec, dict):
            raise CensusError(f"tensor entry {key!r} is not an object in {path}")
        if set(spec.keys()) != {"dtype", "shape", "data_offsets"}:
            raise CensusError(
                f"tensor {key!r} entry must have exact keys dtype/shape/data_offsets in {path}"
            )

        dtype = spec.get("dtype")
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
            raise CensusError(f"tensor {key!r} has unknown/invalid dtype {dtype!r} in {path}")
        dtype_size = DTYPE_BYTES[dtype]

        shape = spec.get("shape")
        if not isinstance(shape, list):
            raise CensusError(f"tensor {key!r} shape is not a list in {path}")
        for dim in shape:
            if type(dim) is not int or dim < 0 or dim > MAX_I64:
                raise CensusError(f"tensor {key!r} has invalid shape dim {dim!r} in {path}")
        numel = 1
        for dim in shape:
            if dim != 0 and numel > MAX_I64 // dim:
                raise CensusError(f"tensor {key!r} element count overflows int64 in {path}")
            numel *= dim
        expected_bytes = numel * dtype_size

        offsets = spec.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise CensusError(f"tensor {key!r} data_offsets must be [start, end] in {path}")
        start, end = offsets
        if type(start) is not int or type(end) is not int:
            raise CensusError(f"tensor {key!r} data_offsets must be integers in {path}")
        if start < 0 or end < 0:
            raise CensusError(f"tensor {key!r} negative data_offsets {offsets} in {path}")
        if start > end:
            raise CensusError(f"tensor {key!r} inverted data_offsets {offsets} in {path}")
        if start > MAX_I64 or end > MAX_I64:
            raise CensusError(f"tensor {key!r} data_offsets overflow int64 in {path}")
        if end > data_region_bytes:
            raise CensusError(
                f"tensor {key!r} data_offsets {offsets} exceed data region {data_region_bytes} in {path}"
            )

        actual_bytes = end - start
        if actual_bytes != expected_bytes:
            raise CensusError(
                f"tensor {key!r} dtype byte-size mismatch: dtype={dtype} shape={shape} "
                f"expects {expected_bytes} bytes, data_offsets give {actual_bytes} in {path}"
            )

        if end > start:
            intervals.append((start, end, key))

        tensors.append(
            {
                "key": key,
                "shape": list(shape),
                "dtype": dtype,
                "bytes": actual_bytes,
                "numel": numel,
                "data_offsets": [start, end],
            }
        )

    intervals.sort(key=lambda t: (t[0], t[1]))
    prev_end = 0
    for start, end, key in intervals:
        if start < prev_end:
            raise CensusError(f"overlapping data_offsets for tensor {key!r} in {path}")
        if start > prev_end:
            raise CensusError(
                f"payload hole/gap of {start - prev_end} bytes before tensor {key!r} in {path}"
            )
        prev_end = end
    if prev_end != data_region_bytes:
        raise CensusError(
            f"payload trailing bytes / uncovered data region: covered {prev_end} of "
            f"{data_region_bytes} bytes (trailing bytes not allowed) in {path}"
        )

    tensors.sort(key=lambda t: t["key"])
    total_bytes = sum(t["bytes"] for t in tensors)
    dtype_counts: Dict[str, int] = {}
    dtype_bytes: Dict[str, int] = {}
    for t in tensors:
        dtype_counts[t["dtype"]] = dtype_counts.get(t["dtype"], 0) + 1
        dtype_bytes[t["dtype"]] = dtype_bytes.get(t["dtype"], 0) + t["bytes"]

    return {
        "file_name": path.name,
        "file_size_bytes": file_size,
        "header_len": header_len,
        "header_sha256": sha256_bytes(header_bytes),
        "data_region_offset": 8 + header_len,
        "data_region_bytes": data_region_bytes,
        "metadata": metadata,
        "tensor_count": len(tensors),
        "total_tensor_bytes": total_bytes,
        "dtype_counts": dtype_counts,
        "dtype_bytes": dtype_bytes,
        "tensors": tensors,
    }


def _slim(t: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = {
        "key": t["key"],
        "shape": list(t["shape"]),
        "dtype": t["dtype"],
        "bytes": t["bytes"],
    }
    if extra:
        out.update(extra)
    return out


def categorize_transformer(hdr: Dict[str, Any]) -> Dict[str, Any]:
    blocks: Dict[int, List[Dict[str, Any]]] = {}
    non_block_buckets: Dict[str, List[Dict[str, Any]]] = {
        "adaln_single": [],
        "connectors": [],
        "patchify_proj": [],
        "output": [],
        "other": [],
    }

    for t in hdr["tensors"]:
        key = t["key"]
        m = BLOCK_RE.search(key)
        if m:
            idx = int(m.group(1))
            blocks.setdefault(idx, []).append(t)
            continue
        if "adaln_single" in key:
            cat = "adaln_single"
        elif "connector" in key:
            cat = "connectors"
        elif "patchify_proj" in key:
            cat = "patchify_proj"
        elif any(tok in key for tok in ("proj_out", "output", "norm_out", "final_layer")):
            cat = "output"
        else:
            cat = "other"
        non_block_buckets[cat].append(_slim(t, {"category": cat}))

    sorted_block_ids = sorted(blocks.keys())
    per_block = [
        {
            "block": b,
            "tensor_count": len(blocks[b]),
            "bytes": sum(t["bytes"] for t in blocks[b]),
        }
        for b in sorted_block_ids
    ]
    block_tensor_count = sum(b["tensor_count"] for b in per_block)
    block_bytes = sum(b["bytes"] for b in per_block)

    by_category = {}
    for cat, items in non_block_buckets.items():
        by_category[cat] = {
            "count": len(items),
            "bytes": sum(x["bytes"] for x in items),
            "tensors": items,
        }
    non_block_all = [x for cat in non_block_buckets for x in non_block_buckets[cat]]
    non_block_all.sort(key=lambda x: x["key"])

    return {
        "file_name": hdr["file_name"],
        "file_size_bytes": hdr["file_size_bytes"],
        "header_len": hdr["header_len"],
        "header_sha256": hdr["header_sha256"],
        "metadata": hdr["metadata"],
        "tensor_count": hdr["tensor_count"],
        "total_tensor_bytes": hdr["total_tensor_bytes"],
        "dtype_counts": hdr["dtype_counts"],
        "dtype_bytes": hdr["dtype_bytes"],
        "num_block_layers": len(sorted_block_ids),
        "block_indices": sorted_block_ids,
        "max_block_index": max(sorted_block_ids) if sorted_block_ids else None,
        "block_tensors": {
            "count": block_tensor_count,
            "bytes": block_bytes,
            "per_block": per_block,
            "block_0": [_slim(t) for t in blocks.get(0, [])],
        },
        "non_block": {
            "count": len(non_block_all),
            "bytes": sum(x["bytes"] for x in non_block_all),
            "by_category": by_category,
            "tensors": non_block_all,
        },
    }


def _is_skippable_te_key(key: str) -> Tuple[bool, str]:
    for tok in VISION_SKIP_TOKENS:
        if tok in key:
            return True, "vision"
    for tok in AUDIO_SKIP_TOKENS:
        if tok in key:
            return True, "audio"
    return False, ""


def _tokenizer_candidates(tensors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Match ONLY exact 'tokenizer_json' or dotted '*.tokenizer_json' (never 'not_tokenizer_json')."""
    exact = [t for t in tensors if t["key"] == "tokenizer_json"]
    if exact:
        return exact
    return [t for t in tensors if t["key"].endswith(".tokenizer_json")]


def categorize_text_encoder(hdr: Dict[str, Any]) -> Dict[str, Any]:
    layer_ids: set[int] = set()
    layer_tensors: List[Dict[str, Any]] = []
    non_layer_tensors: List[Dict[str, Any]] = []
    skippable: List[Dict[str, Any]] = []
    skippable_vision_bytes = 0
    skippable_audio_bytes = 0
    proj_items: List[Dict[str, Any]] = []

    for t in hdr["tensors"]:
        key = t["key"]
        # Check skippable vision/audio prefixes BEFORE layer matching so
        # vision_model.encoder.layers.N.* never counts as a text layer.
        skip, kind = _is_skippable_te_key(key)
        if skip:
            s = _slim(t, {"skip_kind": kind})
            skippable.append(s)
            if kind == "vision":
                skippable_vision_bytes += t["bytes"]
            else:
                skippable_audio_bytes += t["bytes"]
            continue

        m = LAYER_RE.search(key)
        if m:
            layer_ids.add(int(m.group(1)))
            layer_tensors.append(_slim(t))
            continue

        non_layer_tensors.append(_slim(t))
        if "text_embedding_projection" in key:
            proj_items.append(_slim(t))

    tokenizer_candidates = _tokenizer_candidates(hdr["tensors"])
    tok_info: Dict[str, Any] = {
        "present": bool(tokenizer_candidates),
        "key": tokenizer_candidates[0]["key"] if tokenizer_candidates else None,
        "size_bytes": tokenizer_candidates[0]["bytes"] if tokenizer_candidates else 0,
        "dtype": tokenizer_candidates[0]["dtype"] if tokenizer_candidates else None,
        "shape": list(tokenizer_candidates[0]["shape"]) if tokenizer_candidates else None,
    }
    # If tokenizer_json was also included in non_layer_tensors above, keep it there too
    # (it is genuinely non-layer); explicit tokenizer_json field makes presence unambiguous.

    layer_tensor_count = len(layer_tensors)
    layer_bytes = sum(x["bytes"] for x in layer_tensors)
    non_layer_keys = [x["key"] for x in non_layer_tensors] + [x["key"] for x in skippable]
    non_layer_keys.sort()

    return {
        "file_name": hdr["file_name"],
        "file_size_bytes": hdr["file_size_bytes"],
        "header_len": hdr["header_len"],
        "header_sha256": hdr["header_sha256"],
        "metadata": hdr["metadata"],
        "tensor_count": hdr["tensor_count"],
        "total_tensor_bytes": hdr["total_tensor_bytes"],
        "dtype_counts": hdr["dtype_counts"],
        "dtype_bytes": hdr["dtype_bytes"],
        "num_layers": len(layer_ids),
        "layer_indices": sorted(layer_ids),
        "max_layer_index": max(layer_ids) if layer_ids else None,
        "layers": {
            "count": len(layer_ids),
            "tensor_count": layer_tensor_count,
            "bytes": layer_bytes,
        },
        "non_layer": {
            "count": len(non_layer_keys),
            "keys": non_layer_keys,
            "bytes": sum(x["bytes"] for x in non_layer_tensors)
            + sum(x["bytes"] for x in skippable),
            "load_bearing_tensors": non_layer_tensors,
            "load_bearing_bytes": sum(x["bytes"] for x in non_layer_tensors),
        },
        "skippable_vision_audio_proj": {
            "count": len(skippable),
            "bytes": skippable_vision_bytes + skippable_audio_bytes,
            "vision_bytes": skippable_vision_bytes,
            "audio_bytes": skippable_audio_bytes,
            "keys": [x["key"] for x in skippable],
            "tensors": skippable,
        },
        "text_embedding_projection": {
            "count": len(proj_items),
            "bytes": sum(x["bytes"] for x in proj_items),
            "shapes": {x["key"]: x["shape"] for x in proj_items},
            "tensors": proj_items,
        },
        "tokenizer_json": tok_info,
    }


def categorize_upscaler(hdr: Dict[str, Any]) -> Dict[str, Any]:
    items = [_slim(t) for t in hdr["tensors"]]
    groups: Dict[str, Dict[str, int]] = {}
    for t in hdr["tensors"]:
        prefix = t["key"].split(".", 1)[0] if "." in t["key"] else "(root)"
        g = groups.setdefault(prefix, {"count": 0, "bytes": 0})
        g["count"] += 1
        g["bytes"] += t["bytes"]
    return {
        "file_name": hdr["file_name"],
        "file_size_bytes": hdr["file_size_bytes"],
        "header_len": hdr["header_len"],
        "header_sha256": hdr["header_sha256"],
        "metadata": hdr["metadata"],
        "tensor_count": hdr["tensor_count"],
        "total_tensor_bytes": hdr["total_tensor_bytes"],
        "dtype_counts": hdr["dtype_counts"],
        "dtype_bytes": hdr["dtype_bytes"],
        "groups": groups,
        "tensors": items,
    }


def categorize_video_vae(hdr: Dict[str, Any]) -> Dict[str, Any]:
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "Encoder": [],
        "NADiffusionDecoder": [],
        "per_channel_statistics": [],
        "other": [],
    }
    for t in hdr["tensors"]:
        key = t["key"]
        norm = key
        if norm.startswith("model."):
            norm = norm[len("model."):]
        low = norm.lower()
        if "per_channel_statistics" in low:
            cat = "per_channel_statistics"
        elif low.startswith("encoder.") or ".encoder." in low or norm.startswith("Encoder"):
            cat = "Encoder"
        elif "nadiffusiondecoder" in low or low.startswith("decoder.") or ".decoder." in low or "decoder" in low:
            cat = "NADiffusionDecoder"
        else:
            cat = "other"
        buckets[cat].append(_slim(t, {"category": cat}))

    summary = {}
    for k, items in buckets.items():
        summary[k] = {
            "count": len(items),
            "bytes": sum(x["bytes"] for x in items),
            "tensors": items,
        }
    return {
        "file_name": hdr["file_name"],
        "file_size_bytes": hdr["file_size_bytes"],
        "header_len": hdr["header_len"],
        "header_sha256": hdr["header_sha256"],
        "metadata": hdr["metadata"],
        "tensor_count": hdr["tensor_count"],
        "total_tensor_bytes": hdr["total_tensor_bytes"],
        "dtype_counts": hdr["dtype_counts"],
        "dtype_bytes": hdr["dtype_bytes"],
        "groups": summary,
        "Encoder": summary["Encoder"],
        "NADiffusionDecoder": summary["NADiffusionDecoder"],
        "per_channel_statistics": summary["per_channel_statistics"],
        "other": summary["other"],
    }


def categorize_audio_vae(hdr: Dict[str, Any]) -> Dict[str, Any]:
    audio_items: List[Dict[str, Any]] = []
    vocoder_items: List[Dict[str, Any]] = []
    for t in hdr["tensors"]:
        if "vocoder" in t["key"].lower():
            vocoder_items.append(_slim(t))
        else:
            audio_items.append(_slim(t))
    return {
        "file_name": hdr["file_name"],
        "file_size_bytes": hdr["file_size_bytes"],
        "header_len": hdr["header_len"],
        "header_sha256": hdr["header_sha256"],
        "metadata": hdr["metadata"],
        "tensor_count": hdr["tensor_count"],
        "total_tensor_bytes": hdr["total_tensor_bytes"],
        "dtype_counts": hdr["dtype_counts"],
        "dtype_bytes": hdr["dtype_bytes"],
        "audio_vae": {
            "label": "Audio VAE",
            "count": len(audio_items),
            "bytes": sum(x["bytes"] for x in audio_items),
            "tensors": audio_items,
        },
        "vocoder": {
            "label": "Vocoder",
            "count": len(vocoder_items),
            "bytes": sum(x["bytes"] for x in vocoder_items),
            "tensors": vocoder_items,
        },
    }


def _parse_manifest_entries(manifest: Any) -> List[Tuple[str, Optional[str], Optional[int]]]:
    """Normalize model-verification.json formats into (path, sha256, size) tuples."""
    entries: List[Tuple[str, Optional[str], Optional[int]]] = []

    def _hex64(v: Any) -> Optional[str]:
        if isinstance(v, str) and len(v) == 64:
            try:
                int(v, 16)
                return v.lower()
            except ValueError:
                return None
        return None

    def _pick_sha(d: Dict[str, Any]) -> Optional[str]:
        # Expected-digest keys ONLY. Never fall back to actual/direct_actual/ordinary_actual.
        if "expected" in d:
            h = _hex64(d["expected"])
            if h is None:
                raise CensusError("manifest entry has malformed 'expected' sha256 digest (fail closed)")
            return h
        for k in ("sha256", "lfs_sha256", "oid"):
            if k in d:
                h = _hex64(d[k])
                if h is not None:
                    return h
        return None

    def _pick_size(d: Dict[str, Any]) -> Optional[int]:
        for k in ("size", "bytes", "expected_size", "lfs_size"):
            v = d.get(k)
            if type(v) is int and v >= 0:
                return v
        return None

    files_obj = manifest.get("files") if isinstance(manifest, dict) else None
    if isinstance(files_obj, list):
        for item in files_obj:
            if not isinstance(item, dict):
                raise CensusError("model-verification.json files[] entry is not an object")
            p = item.get("path") or item.get("file") or item.get("name") or item.get("filename")
            if not isinstance(p, str) or not p:
                raise CensusError("model-verification.json files[] entry missing path")
            entries.append((p, _pick_sha(item), _pick_size(item)))
    elif isinstance(files_obj, dict):
        for p, val in files_obj.items():
            if not isinstance(p, str) or not p:
                raise CensusError("model-verification.json files key has invalid path")
            if isinstance(val, str):
                entries.append((p, _hex64(val), None))
            elif isinstance(val, dict):
                entries.append((p, _pick_sha(val), _pick_size(val)))
            else:
                raise CensusError(f"unsupported model-verification.json entry for {p}")
    elif isinstance(manifest, dict) and manifest and all(
        isinstance(k, str) and _hex64(v) for k, v in manifest.items()
    ):
        for p, v in manifest.items():
            entries.append((p, _hex64(v), None))
    else:
        raise CensusError("model-verification.json has no recognizable files list/mapping")

    if not entries:
        raise CensusError("model-verification.json contains zero file entries (fail-closed)")
    return entries


def verify_sha256_manifest(model_dir: Path, manifest_path: Path) -> Dict[str, Any]:
    if not manifest_path.is_file():
        raise CensusError(f"--verify-sha256 manifest not found: {manifest_path}")
    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CensusError(f"cannot read --verify-sha256 manifest {manifest_path}: {exc}") from exc
    manifest = strict_json_loads(manifest_text, str(manifest_path))
    entries = _parse_manifest_entries(manifest)

    canonical_rels = {str(PurePosixPath(rel)) for rel in MODEL_FILES.values()}
    normalized_entries: List[Tuple[str, str, Optional[str], Optional[int]]] = []
    seen_paths: set[str] = set()
    for rel_str, expected_sha, expected_size in entries:
        rel_norm = rel_str.replace("\\", "/")
        pure = PurePosixPath(rel_norm)
        is_drive_abs = len(rel_norm) >= 2 and rel_norm[0].isalpha() and rel_norm[1] == ":"
        if pure.is_absolute() or rel_norm.startswith("/") or is_drive_abs:
            raise CensusError(f"absolute paths are not allowed in sha256 manifest: {rel_str!r}")
        raw_parts = rel_norm.split("/")
        if ".." in raw_parts:
            raise CensusError(f"manifest path escapes model directory: {rel_str!r}")
        clean_parts = [part for part in raw_parts if part not in (".",)]
        if not clean_parts or any(part == "" for part in clean_parts):
            raise CensusError(f"manifest path has empty or invalid components: {rel_str!r}")
        # Tolerate a single leading model-dir basename prefix, still resolved ONLY under model_dir.
        if clean_parts[0] == model_dir.name and len(clean_parts) > 1:
            clean_parts = clean_parts[1:]
        norm_rel = "/".join(clean_parts)
        if norm_rel in seen_paths:
            raise CensusError(f"duplicate manifest path (unique coverage required): {norm_rel!r}")
        seen_paths.add(norm_rel)
        normalized_entries.append((norm_rel, rel_str, expected_sha, expected_size))

    covered_canonical = {n for (n, _, _, _) in normalized_entries if n in canonical_rels}
    if covered_canonical != canonical_rels:
        missing = sorted(canonical_rels - covered_canonical)
        raise CensusError(
            f"manifest must uniquely cover all {len(canonical_rels)} canonical MODEL_FILES; "
            f"missing coverage for: {missing}"
        )

    try:
        base_real = model_dir.resolve(strict=True)
    except OSError as exc:
        raise CensusError(f"cannot resolve model_dir {model_dir}: {exc}") from exc

    results: List[Dict[str, Any]] = []
    all_ok = True
    for norm_rel, rel_str, expected_sha, expected_size in normalized_entries:
        cand = model_dir.joinpath(*norm_rel.split("/"))
        try:
            resolved = cand.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise CensusError(f"cannot resolve manifest path {rel_str!r}: {exc}") from exc
        if not resolved.is_relative_to(base_real):
            raise CensusError(
                f"manifest path symlink escape outside model_dir rejected: {rel_str!r}"
            )

        found_path: Optional[Path] = resolved if resolved.is_file() else None

        item_res: Dict[str, Any] = {
            "path": rel_str,
            "expected_sha256": expected_sha,
            "expected_size": expected_size,
            "found": found_path is not None,
        }
        if found_path is None:
            item_res.update({"ok": False, "error": "missing file"})
            all_ok = False
            results.append(item_res)
            continue

        actual_size = found_path.stat().st_size
        size_ok = (expected_size is None) or (actual_size == expected_size)
        item_res["actual_size"] = actual_size
        item_res["size_ok"] = size_ok
        item_res["resolved_path_name"] = found_path.name

        if not size_ok:
            # Fail closed immediately on size mismatch without hashing wrong-size data.
            item_res.update(
                {
                    "ok": False,
                    "actual_sha256": None,
                    "digest_ok": False,
                    "error": "byte size mismatch (hash skipped)",
                }
            )
            all_ok = False
            results.append(item_res)
            continue

        if expected_sha is None:
            item_res.update(
                {
                    "ok": False,
                    "actual_sha256": None,
                    "digest_ok": False,
                    "error": "missing expected sha256 in manifest (actual-only digests are not accepted)",
                }
            )
            all_ok = False
            results.append(item_res)
            continue

        actual_sha, hashed_bytes = sha256_file_streaming(found_path, SHA256_CHUNK_BYTES)
        digest_ok = (expected_sha is not None) and (actual_sha == expected_sha)
        item_res["actual_sha256"] = actual_sha
        item_res["hashed_bytes"] = hashed_bytes
        item_res["digest_ok"] = digest_ok
        item_res["ok"] = bool(size_ok and digest_ok)
        if not item_res["ok"]:
            item_res["error"] = "missing expected sha256 in manifest" if expected_sha is None else "sha256 mismatch"
            all_ok = False
        results.append(item_res)

    return {
        "ok": all_ok,
        "manifest_path_name": manifest_path.name,
        "checked_files": len(results),
        "passed_files": sum(1 for r in results if r["ok"]),
        "chunk_bytes": SHA256_CHUNK_BYTES,
        "files": results,
    }


def extract_tokenizer_json(hdr: Dict[str, Any], model_dir: Path, out_path: Path) -> Dict[str, Any]:
    te_path = model_dir / TEXT_ENCODER_REL
    if _paths_alias(out_path, te_path):
        raise CensusError(f"--extract-tokenizer output aliases input safetensors file: {out_path}")

    matches = _tokenizer_candidates(hdr["tensors"])
    if not matches:
        raise CensusError(f"tokenizer_json tensor not found in {te_path}")
    if len(matches) > 1:
        raise CensusError("ambiguous multiple .tokenizer_json tensors present without exact key")
    tok_tensor = matches[0]
    tok_key = tok_tensor["key"]

    if tok_tensor["dtype"] != "U8":
        raise CensusError(
            f"tokenizer_json tensor {tok_key!r} has dtype {tok_tensor['dtype']} (expected U8)"
        )
    shape = tok_tensor["shape"]
    if not isinstance(shape, list) or len(shape) != 1:
        raise CensusError(
            f"tokenizer_json tensor {tok_key!r} must be a 1D U8 vector (shape={shape})"
        )
    start, end = tok_tensor["data_offsets"]
    nbytes = end - start
    if nbytes <= 0 or nbytes > MAX_TOKENIZER_BYTES or shape[0] != nbytes:
        raise CensusError(
            f"tokenizer_json tensor has invalid byte size {nbytes} (max {MAX_TOKENIZER_BYTES})"
        )

    abs_offset = hdr["data_region_offset"] + start
    payload = bytearray()
    h = hashlib.sha256()
    with open(te_path, "rb") as f:
        f.seek(abs_offset, os.SEEK_SET)
        remaining = nbytes
        while remaining > 0:
            chunk = f.read(min(SHA256_CHUNK_BYTES, remaining))
            if not chunk:
                raise CensusError("unexpected EOF while streaming tokenizer_json payload")
            payload.extend(chunk)
            h.update(chunk)
            remaining -= len(chunk)

    raw = bytes(payload)
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise CensusError(f"tokenizer_json payload is not valid UTF-8: {exc}") from exc
    # Strict JSON object validation BEFORE touching destination path.
    tok_obj = strict_json_loads(text, "tokenizer_json payload")
    if not isinstance(tok_obj, dict):
        raise CensusError("tokenizer_json payload must be a JSON object (got non-object root)")

    atomic_write_bytes(out_path, raw)
    return {
        "ok": True,
        "tensor_key": tok_key,
        "output_name": out_path.name,
        "bytes": nbytes,
        "sha256": h.hexdigest(),
        "utf8_and_json_validated": True,
        "atomic_rename": True,
    }


def run_census(args: argparse.Namespace) -> Dict[str, Any]:
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise CensusError(f"--model-dir is not a directory: {model_dir}")

    out_path = Path(args.out)
    tok_out_path = Path(args.extract_tokenizer) if args.extract_tokenizer else None
    input_paths: List[Path] = [model_dir / rel for rel in MODEL_FILES.values()]
    if args.verify_sha256:
        input_paths.append(Path(args.verify_sha256))
    if args.test_prompt_json:
        input_paths.append(Path(args.test_prompt_json))
    output_paths = [out_path] + ([tok_out_path] if tok_out_path is not None else [])
    for op in output_paths:
        for ip in input_paths:
            if _paths_alias(op, ip):
                raise CensusError(f"canonical input/output path alias rejected: output {op} aliases {ip}")
    if tok_out_path is not None and _paths_alias(out_path, tok_out_path):
        raise CensusError("--out and --extract-tokenizer alias the same destination file")

    raw_headers: Dict[str, Dict[str, Any]] = {}
    for comp, rel in MODEL_FILES.items():
        p = model_dir / rel
        if not p.is_file():
            raise CensusError(f"missing required {comp} safetensors file: {p}")
        raw_headers[comp] = read_safetensors_header(p)

    sha_report: Optional[Dict[str, Any]] = None
    if args.verify_sha256:
        sha_report = verify_sha256_manifest(model_dir, Path(args.verify_sha256))
        if not sha_report["ok"]:
            raise CensusError(
                f"SHA-256 verification failed: {sha_report['passed_files']}/"
                f"{sha_report['checked_files']} files passed"
            )

    tok_extract: Optional[Dict[str, Any]] = None
    if args.extract_tokenizer:
        tok_extract = extract_tokenizer_json(
            raw_headers["text_encoder"], model_dir, Path(args.extract_tokenizer)
        )

    test_prompt: Optional[Dict[str, Any]] = None
    if args.test_prompt_json:
        tp_path = Path(args.test_prompt_json)
        if not tp_path.is_file():
            raise CensusError(f"--test-prompt-json file not found: {tp_path}")
        if tp_path.stat().st_size > MAX_TEST_PROMPT_BYTES:
            raise CensusError(
                f"--test-prompt-json exceeds {MAX_TEST_PROMPT_BYTES} byte cap: {tp_path}"
            )
        with open(tp_path, "rb") as tf:
            tp_raw = tf.read(MAX_TEST_PROMPT_BYTES + 1)
        if len(tp_raw) > MAX_TEST_PROMPT_BYTES:
            raise CensusError(
                f"--test-prompt-json exceeds {MAX_TEST_PROMPT_BYTES} byte cap: {tp_path}"
            )
        tp_obj = strict_json_loads(tp_raw.decode("utf-8", errors="strict"), str(tp_path))
        info: Dict[str, Any] = {
            "ok": True,
            "file_name": tp_path.name,
            "bytes": len(tp_raw),
            "sha256": sha256_bytes(tp_raw),
            "top_level_type": type(tp_obj).__name__,
        }
        if isinstance(tp_obj, dict):
            info["keys"] = sorted(str(k) for k in tp_obj.keys())
            for field in ("prompt", "text", "positive", "caption", "prompt_text"):
                v = tp_obj.get(field)
                if isinstance(v, str) and v:
                    info["prompt_field"] = field
                    info["prompt"] = v
                    info["prompt_chars"] = len(v)
                    break
        elif isinstance(tp_obj, list):
            info["item_count"] = len(tp_obj)
        test_prompt = info

    return {
        "schema": "arcane.ltx25.header_census.v1",
        "ok": True,
        "reads_weights_for_census": False,
        "limits": {
            "max_header_bytes": MAX_HEADER_BYTES,
            "sha256_chunk_bytes": SHA256_CHUNK_BYTES,
            "max_tokenizer_bytes": MAX_TOKENIZER_BYTES,
            "max_test_prompt_bytes": MAX_TEST_PROMPT_BYTES,
        },
        "files": {
            "transformer": categorize_transformer(raw_headers["transformer"]),
            "text_encoder": categorize_text_encoder(raw_headers["text_encoder"]),
            "upscaler": categorize_upscaler(raw_headers["upscaler"]),
            "video_vae": categorize_video_vae(raw_headers["video_vae"]),
            "audio_vae": categorize_audio_vae(raw_headers["audio_vae"]),
        },
        "sha256_verification": sha_report,
        "tokenizer_extraction": tok_extract,
        "test_prompt": test_prompt,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Header-only LTX 2.5 safetensors census (no weight tensors loaded into RAM)."
    )
    ap.add_argument("--model-dir", required=True, help="LTX 2.5 model root directory")
    ap.add_argument("--out", required=True, help="Output census JSON path (atomic write)")
    ap.add_argument(
        "--verify-sha256",
        default=None,
        help="model-verification.json path; stream 16 MiB chunks to verify size and SHA-256",
    )
    ap.add_argument(
        "--extract-tokenizer",
        default=None,
        help="Output path for extracted tokenizer_json U8 tensor (UTF-8/JSON validated, atomic)",
    )
    ap.add_argument(
        "--test-prompt-json",
        default=None,
        help="Optional prompt fixture JSON (e.g. kittens-01.json) to summarize in census",
    )
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    try:
        report = run_census(args)
        out_bytes = (json.dumps(report, indent=2, sort_keys=False) + "\n").encode("utf-8")
        atomic_write_bytes(Path(args.out), out_bytes)
    except (CensusError, OSError, ValueError) as exc:
        print(f"ltx25_header_census: ERROR: {exc}", file=sys.stderr)
        return 1

    te = report["files"]["text_encoder"]
    tr = report["files"]["transformer"]
    print(
        f"ltx25_header_census: OK blocks={tr['num_block_layers']} "
        f"te_layers={te['num_layers']} tokenizer_json={te['tokenizer_json']['present']} "
        f"out={args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
