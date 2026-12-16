"""Fast pure-Python GGUF metadata header reader (v2/v3).

Reads only the GGUF header metadata key/value section without loading tensor weights.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

GGUF_MAGIC = b"GGUF"

# GGUF scalar value type sizes in bytes (excluding string=8 and array=9)
_SCALAR_FMT: dict[int, tuple[str, int]] = {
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

# Standard GGUF file_type labels (subset covering common quants)
FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    32: "BF16",
    36: "IQ4_XS",
}

DEFAULT_WANT_KEYS = frozenset({
    "general.architecture",
    "general.name",
    "general.basename",
    "general.size_label",
    "general.file_type",
    "general.quantization_version",
    "general.type",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.chat_template",
})


def _read_exact(fh, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF reading GGUF header (wanted {n} bytes, got {len(buf)})")
    return buf


def _read_str(fh) -> bytes:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Implausible GGUF string length: {length}")
    return _read_exact(fh, length)


def _skip_value(fh, vtype: int) -> None:
    if vtype == 8:
        (length,) = struct.unpack("<Q", _read_exact(fh, 8))
        fh.seek(length, 1)
        return
    if vtype == 9:
        atype, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if atype == 8:
            for _ in range(count):
                (length,) = struct.unpack("<Q", _read_exact(fh, 8))
                fh.seek(length, 1)
        else:
            _, sz = _SCALAR_FMT[atype]
            fh.seek(sz * count, 1)
        return
    _, sz = _SCALAR_FMT[vtype]
    fh.seek(sz, 1)


def _read_value(fh, vtype: int) -> Any:
    if vtype == 8:
        return _read_str(fh).decode("utf-8", errors="replace")
    if vtype == 9:
        atype, count = struct.unpack("<IQ", _read_exact(fh, 12))
        # Skip huge arrays (e.g., vocab token lists) cleanly
        if count > 1024:
            if atype == 8:
                for _ in range(count):
                    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
                    fh.seek(length, 1)
            else:
                _, sz = _SCALAR_FMT[atype]
                fh.seek(sz * count, 1)
            return f"<array[{count}]>"
        if atype == 8:
            return [_read_str(fh).decode("utf-8", errors="replace") for _ in range(count)]
        fmt, sz = _SCALAR_FMT[atype]
        raw = _read_exact(fh, sz * count)
        return [struct.unpack_from(fmt, raw, i * sz)[0] for i in range(count)]
    fmt, sz = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, _read_exact(fh, sz))[0]


# Matches the standalone DeepSeek 1214 table accepted by the native Engram reader.
_PLE_ROWS = 768022850


def validate_standalone_mxfp8_ple(raw: str) -> Path:
    """Check the validated sidecar layout, without reading or hashing the table payload."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("--ple requires a non-empty standalone MXFP8 table path")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"--ple table not found: {path}")
    if _SPLIT_SHARD_RE.search(path.name):
        raise ValueError("--ple requires a standalone MXFP8 table, not a numbered model shard")
    try:
        with path.open("rb") as fh:
            if _read_exact(fh, 4) != GGUF_MAGIC:
                raise ValueError("not a GGUF")
            version, tensors, count = struct.unpack("<IQQ", _read_exact(fh, 20))
            if version != 3 or tensors != 1 or count > 100000:
                raise ValueError("expected one tensor in a GGUF v3 sidecar")
            numbers = {"split.count", "split.no", "split.tensors.count", "general.alignment"}
            meta: dict[str, Any] = {}
            seen = set()
            for _ in range(count):
                key = _read_str(fh).decode("utf-8")
                if key in seen:
                    raise ValueError(f"duplicate GGUF key {key}")
                seen.add(key)
                kind, = struct.unpack("<I", _read_exact(fh, 4))
                if key in numbers:
                    if kind not in (0, 1, 2, 3, 4, 5, 10, 11):
                        raise ValueError(f"expected integer {key}")
                    meta[key] = _read_value(fh, kind)
                elif key == "general.architecture":
                    if kind != 8 or _read_value(fh, kind) != "deepseek41":
                        raise ValueError("expected deepseek41 architecture")
                else:
                    _skip_value(fh, kind)
            if (meta.get("split.count"), meta.get("split.no"), meta.get("split.tensors.count")) != (1, 0, 1043):
                raise ValueError("expected standalone DeepSeek 1214 split metadata")
            name = _read_str(fh)
            dims, = struct.unpack("<I", _read_exact(fh, 4))
            if name != b"per_layer_token_embd.weight" or dims != 2:
                raise ValueError("missing standalone Engram tensor")
            width, rows, kind, offset = struct.unpack("<QQIQ", _read_exact(fh, 28))
            if (width, rows, kind) != (256, _PLE_ROWS, 43):
                raise ValueError("wrong Engram tensor shape or type (expected MXFP8)")
            align = meta.get("general.alignment", 32)
            if align <= 0 or align & (align - 1) or offset % align:
                raise ValueError("invalid GGUF alignment")
            start = -(-fh.tell() // align) * align + offset
            if start + rows * (width // 32) * 33 > path.stat().st_size:
                raise ValueError("truncated MXFP8 Engram table")
    except (ValueError, KeyError) as exc:
        raise ValueError(f"--ple incompatible standalone table {path}: {exc}") from exc
    return path


def read_gguf_meta(path: str | Path, include_chat_template: bool = False) -> dict[str, Any]:
    """Read key metadata fields from a GGUF file header."""
    p = Path(path)
    meta: dict[str, Any] = {
        "path": str(p),
        "bytes": p.stat().st_size,
        "architecture": None,
        "name": None,
        "file_type": None,
        "file_type_name": None,
        "context_length": None,
        "block_count": 0,
        "embedding_length": 0,
        "expert_count": 0,
        "expert_used_count": 0,
        "nextn_predict_layers": 0,
        "hyper_connection_count": 0,
        "shared_kv_layers": 0,
        "n_embd_per_layer": 0,
        "vocab_size": 0,
        "tokenizer_model": None,
        "tokenizer_pre": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "gguf_type": None,
    }
    with p.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (bad magic {magic!r}): {p}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
        meta["gguf_version"] = version
        meta["tensor_count"] = tensor_count
        meta["kv_count"] = kv_count

        arch: str | None = None
        for _ in range(kv_count):
            key = _read_str(fh).decode("utf-8", errors="replace")
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            if key == "tokenizer.ggml.tokens" and vtype == 9:
                atype, count = struct.unpack("<IQ", _read_exact(fh, 12))
                meta["vocab_size"] = int(count)
                if atype == 8:
                    for _ in range(count):
                        (length,) = struct.unpack("<Q", _read_exact(fh, 8))
                        fh.seek(length, 1)
                else:
                    _, sz = _SCALAR_FMT[atype]
                    fh.seek(sz * count, 1)
                continue
            want = (
                key in DEFAULT_WANT_KEYS
                or key.endswith(".context_length")
                or key.endswith(".block_count")
                or key.endswith(".embedding_length")
                or key.endswith(".expert_count")
                or key.endswith(".expert_used_count")
                or key.endswith(".nextn_predict_layers")
                or key.endswith(".hyper_connection.count")
                or key.endswith(".attention.shared_kv_layers")
                or key.endswith(".embedding_length_per_layer_input")
            )
            if key == "tokenizer.chat_template" and not include_chat_template:
                want = False
            if not want:
                _skip_value(fh, vtype)
                continue
            val = _read_value(fh, vtype)
            if key == "general.architecture":
                arch = str(val)
                meta["architecture"] = arch
            elif key == "general.name":
                meta["name"] = str(val)
            elif key == "general.basename" and not meta["name"]:
                meta["name"] = str(val)
            elif key == "general.file_type":
                meta["file_type"] = int(val)
                meta["file_type_name"] = FILE_TYPE_NAMES.get(int(val), str(val))
            elif key == "general.type":
                meta["gguf_type"] = str(val)
            elif key == "tokenizer.ggml.model":
                meta["tokenizer_model"] = str(val)
            elif key == "tokenizer.ggml.pre":
                meta["tokenizer_pre"] = str(val)
            elif key == "tokenizer.ggml.bos_token_id":
                meta["bos_token_id"] = int(val)
            elif key == "tokenizer.ggml.eos_token_id":
                meta["eos_token_id"] = int(val)
            elif key == "tokenizer.chat_template":
                meta["chat_template"] = str(val)
            elif key.endswith(".context_length"):
                if arch is None or key == f"{arch}.context_length":
                    try:
                        meta["context_length"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".block_count"):
                if arch is None or key == f"{arch}.block_count":
                    try:
                        meta["block_count"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".embedding_length"):
                if arch is None or key == f"{arch}.embedding_length":
                    try:
                        meta["embedding_length"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".expert_count"):
                if arch is None or key == f"{arch}.expert_count":
                    try:
                        meta["expert_count"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".expert_used_count"):
                if arch is None or key == f"{arch}.expert_used_count":
                    try:
                        meta["expert_used_count"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".nextn_predict_layers"):
                if arch is None or key == f"{arch}.nextn_predict_layers":
                    try:
                        meta["nextn_predict_layers"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".hyper_connection.count"):
                if arch is None or key == f"{arch}.hyper_connection.count":
                    try:
                        meta["hyper_connection_count"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".attention.shared_kv_layers"):
                if arch is None or key == f"{arch}.attention.shared_kv_layers":
                    try:
                        meta["shared_kv_layers"] = int(val)
                    except (TypeError, ValueError):
                        pass
            elif key.endswith(".embedding_length_per_layer_input"):
                if arch is None or key == f"{arch}.embedding_length_per_layer_input":
                    try:
                        meta["n_embd_per_layer"] = int(val)
                    except (TypeError, ValueError):
                        pass
    return meta


def is_auxiliary_gguf(path: str | Path) -> bool:
    """Return True for drafters (dflash2/dspark/mtp/eagle3/assistant), vision projectors (mmproj), or secondary split shards."""
    name = Path(path).name.lower()
    if any(tok in name for tok in ("mmproj", "dflash", "dspark", "draft", "eagle3", "speculator", "assistant")):
        return True
    if name.startswith("mtp-") or "-mtp." in name or name.endswith("-mtp.gguf"):
        return True
    m = _SPLIT_SHARD_RE.search(name)
    if m and int(m.group(1)) > 1:
        return True
    return False


def split_shard_total_bytes(path: str | Path) -> int:
    """If path is shard 00001-of-NNNNN, return the sum of all shard sizes; else file size."""
    p = Path(path)
    m = _SPLIT_SHARD_RE.search(p.name)
    if not m:
        return p.stat().st_size
    prefix = p.name[: m.start()]
    total = 0
    for cand in p.parent.glob(f"{prefix}-*-of-*.gguf"):
        if cand.is_file():
            total += cand.stat().st_size
    return total or p.stat().st_size
