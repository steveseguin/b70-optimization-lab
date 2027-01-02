#!/usr/bin/env python3
"""Read-only, zero-dependency local GGUF model cache scanner.

Discovers existing GGUF models without duplicating large weights across:
- Ollama ($OLLAMA_MODELS, ~/.ollama/models, %USERPROFILE%\\.ollama\\models)
- LM Studio (~/.lmstudio/models, ~/.cache/lm-studio/models, %USERPROFILE%\\.lmstudio\\models)
- Hugging Face Hub cache ($HF_HOME/hub, ~/.cache/huggingface/hub, %USERPROFILE%\\.cache\\huggingface\\hub)

Safety guarantees:
- Strictly read-only: never creates, edits, links, moves, or deletes files on disk.
- Zero external dependencies: Python 3 standard library only.
- Fail-closed path safety: rejects path traversal, symlink escapes outside
  configured cache roots, symlink loops, broken symlinks, non-regular files,
  unreadable/truncated files, invalid digests/manifests, and non-GGUF files.
- Bounded GGUF header parsing using ``struct`` only to prevent DoS/OOM.

JSON Output Schema (``schema_version = "1.0"``):
{
  "schema_version": "1.0",
  "read_only": true,
  "modified_files": false,
  "hash_mode": "auto" | "full" | "sampled",
  "size_unit": "decimal_gb_1e9",
  "roots_scanned": [
    {
      "source": "ollama" | "lmstudio" | "huggingface",
      "configured_path": str,
      "resolved_path": str,
      "exists": bool,
      "status": "ok" | "missing" | "not_a_directory" | "unreadable"
    }
  ],
  "summary": {
    "total_model_entries": int,
    "unique_model_count": int,
    "duplicate_model_entries": int,
    "unattached_companion_count": int,
    "rejected_count": int,
    "total_logical_bytes": int,
    "total_physical_unique_bytes": int,
    "total_reclaimable_bytes_if_linked": int,
    "total_reclaimable_gb_if_linked": float,
    "total_bytes_after_linking": int
  },
  "total_reclaimable_gb_if_linked": float,
  "models": [
    {
      "id": str,
      "display_name": str,
      "source": "ollama" | "lmstudio" | "huggingface",
      "source_ref": str,
      "role": "model",
      "architecture": str | null,
      "general_name": str | null,
      "gguf_version": int,
      "tensor_count": int,
      "kv_count": int,
      "file_type": int | null,
      "is_split": bool,
      "shard_count": int,
      "entry_path": str,
      "resolved_path": str,
      "size_bytes": int,
      "companion_size_bytes": int,
      "total_size_bytes": int,
      "fingerprint": str,
      "hash_method": "sha256_full" | "sha256_sampled_3x4m" | "split_composite",
      "declared_sha256": str | null,
      "inode_key": str | null,
      "is_duplicate": bool,
      "already_linked_to_canonical": bool,
      "duplicate_group_id": str | null,
      "duplicate_of_id": str | null,
      "reclaimable_bytes_if_linked": int,
      "companions": [ { ...companion file record... } ],
      "companion_warnings": [str],
      "shards": [ { ...split shard record... } ]
    }
  ],
  "unattached_companions": [ { ...companion file record... } ],
  "duplicate_groups": [
    {
      "group_id": str,
      "canonical_id": str,
      "kind": "model" | "companion",
      "fingerprint": str,
      "hash_method": str,
      "size_bytes": int,
      "copy_count": int,
      "distinct_physical_copies": int,
      "reclaimable_bytes_if_linked": int,
      "reclaimable_gb_if_linked": float,
      "members": [str]
    }
  ],
  "reference_plan": [
    {
      "model_id": str,
      "display_name": str,
      "role": "model",
      "ref_path": str,
      "source_path": str,
      "canonical_path": str,
      "action": "read_only_plan",
      "suggested_link_type": "hardlink" | "symlink" | "already_linked",
      "same_filesystem": bool | null,
      "already_linked": bool,
      "reclaimable_bytes": int,
      "reason": str,
      "shards": [ ...optional per-shard ref plans... ],
      "companions": [ ...optional companion ref plans... ]
    }
  ],
  "rejected": [
    {
      "source": "ollama" | "lmstudio" | "huggingface" | "unknown",
      "path": str,
      "reason_code": str,
      "detail": str
    }
  ]
}
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys
from typing import Any, Optional

SCHEMA_VERSION = "1.0"
DECIMAL_GB = 1_000_000_000

# Security & DoS bounds
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_KV_SCAN_ENTRIES = 512
MAX_KV_COUNT_SANITY = 1_000_000
MAX_TENSOR_COUNT_SANITY = 100_000_000
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_STRING_SKIP_BYTES = 2 * 1024 * 1024
MAX_STRING_CAPTURE_CHARS = 256
MAX_ARRAY_ELEMENTS = 10_000_000
MAX_ARRAY_DEPTH = 4

# Hashing bounds
FULL_HASH_MAX_BYTES = 64 * 1024 * 1024
SAMPLE_CHUNK_BYTES = 4 * 1024 * 1024
HASH_STREAM_CHUNK = 1024 * 1024

# GGUF metadata value type IDs (GGUF v2/v3 spec)
GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS = (2, 3)
GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# Ollama media types
OLLAMA_MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
OLLAMA_PROJECTOR_MEDIA_TYPES = {
    "application/vnd.ollama.image.projector",
    "application/vnd.ollama.image.mmproj",
}
OLLAMA_ADAPTER_MEDIA_TYPES = {
    "application/vnd.ollama.image.adapter",
}

DIGEST_RE = re.compile(r"^sha256:([0-9a-fA-F]{64})$")
SPLIT_GGUF_RE = re.compile(
    r"^(?P<base>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]+')

SOURCE_LABELS = {
    "ollama": "Ollama",
    "lmstudio": "LM Studio",
    "huggingface": "Hugging Face",
}

SOURCE_PRIORITY = {
    "lmstudio": 0,
    "huggingface": 1,
    "ollama": 2,
}

SCHEMA_DOC: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "title": "Local GGUF Zero-Duplication Scan Report",
    "type": "object",
    "required": [
        "schema_version",
        "read_only",
        "modified_files",
        "hash_mode",
        "size_unit",
        "roots_scanned",
        "summary",
        "total_reclaimable_gb_if_linked",
        "models",
        "unattached_companions",
        "duplicate_groups",
        "reference_plan",
        "rejected",
    ],
    "properties": {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "read_only": {"type": "boolean", "const": True},
        "modified_files": {"type": "boolean", "const": False},
        "hash_mode": {"type": "string", "enum": ["auto", "full", "sampled"]},
        "size_unit": {"type": "string", "const": "decimal_gb_1e9"},
        "roots_scanned": {"type": "array"},
        "summary": {
            "type": "object",
            "required": [
                "total_model_entries",
                "unique_model_count",
                "duplicate_model_entries",
                "unattached_companion_count",
                "rejected_count",
                "total_logical_bytes",
                "total_physical_unique_bytes",
                "total_reclaimable_bytes_if_linked",
                "total_reclaimable_gb_if_linked",
                "total_bytes_after_linking",
            ],
        },
        "total_reclaimable_gb_if_linked": {"type": "number"},
        "models": {"type": "array"},
        "unattached_companions": {"type": "array"},
        "duplicate_groups": {"type": "array"},
        "reference_plan": {"type": "array"},
        "rejected": {"type": "array"},
    },
    "reason_codes": [
        "PATH_TRAVERSAL",
        "SYMLINK_ESCAPE",
        "SYMLINK_LOOP",
        "BROKEN_SYMLINK",
        "NOT_REGULAR_FILE",
        "UNREADABLE",
        "TRUNCATED_GGUF",
        "INVALID_GGUF_MAGIC",
        "UNSUPPORTED_GGUF_VERSION",
        "SUSPICIOUS_GGUF_HEADER",
        "CORRUPT_GGUF_HEADER",
        "INVALID_DIGEST",
        "MISSING_BLOB",
        "SIZE_MISMATCH",
        "INVALID_MANIFEST_JSON",
        "INVALID_MANIFEST_SCHEMA",
        "MANIFEST_TOO_LARGE",
        "NO_MODEL_LAYER",
        "INCOMPLETE_SPLIT_SHARDS",
        "DUPLICATE_SPLIT_SHARD",
        "INVALID_SPLIT_SHARD_INDEX",
        "ROOT_UNREADABLE",
        "NOT_A_DIRECTORY",
    ],
}


class ScanRejectError(Exception):
    """Raised when a file, manifest, or symlink fails closed."""

    def __init__(self, reason_code: str, detail: str, path: Optional[str] = None) -> None:
        super().__init__(detail)
        self.reason_code = reason_code
        self.detail = detail
        self.path = path


@dataclass
class GGUFHeader:
    version: int
    tensor_count: int
    kv_count: int
    architecture: Optional[str] = None
    general_name: Optional[str] = None
    file_type: Optional[int] = None
    metadata_truncated: bool = False


@dataclass
class ValidatedFile:
    source: str
    role: str  # "model", "projector", "adapter", "mmproj", "shard"
    source_ref: str
    entry_path: str
    resolved_path: str
    size_bytes: int
    st_dev: int
    st_ino: int
    st_nlink: int
    header: GGUFHeader
    fingerprint: str
    hash_method: str
    declared_sha256: Optional[str] = None
    digest_verified: Optional[bool] = None
    part: Optional[int] = None
    total_parts: Optional[int] = None

    @property
    def inode_key(self) -> Optional[str]:
        if self.st_ino == 0:
            return None
        return f"{self.st_dev}:{self.st_ino}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "source_ref": self.source_ref,
            "entry_path": self.entry_path,
            "resolved_path": self.resolved_path,
            "size_bytes": self.size_bytes,
            "gguf_version": self.header.version,
            "tensor_count": self.header.tensor_count,
            "kv_count": self.header.kv_count,
            "architecture": self.header.architecture,
            "general_name": self.header.general_name,
            "file_type": self.header.file_type,
            "fingerprint": self.fingerprint,
            "hash_method": self.hash_method,
            "declared_sha256": self.declared_sha256,
            "digest_verified": self.digest_verified,
            "inode_key": self.inode_key,
            "part": self.part,
            "total_parts": self.total_parts,
        }


@dataclass
class ModelRecord:
    id: str
    display_name: str
    source: str
    source_ref: str
    primary: ValidatedFile
    shards: list[ValidatedFile] = field(default_factory=list)
    companions: list[ValidatedFile] = field(default_factory=list)
    companion_warnings: list[str] = field(default_factory=list)

    @property
    def is_split(self) -> bool:
        return len(self.shards) > 1

    @property
    def model_size_bytes(self) -> int:
        if self.shards:
            return sum(s.size_bytes for s in self.shards)
        return self.primary.size_bytes

    @property
    def companion_size_bytes(self) -> int:
        return sum(c.size_bytes for c in self.companions)

    @property
    def total_size_bytes(self) -> int:
        return self.model_size_bytes + self.companion_size_bytes

    @property
    def fingerprint(self) -> str:
        if self.is_split:
            h = hashlib.sha256()
            for shard in self.shards:
                h.update(f"{shard.part}/{shard.total_parts}:{shard.size_bytes}:{shard.fingerprint}\n".encode("ascii"))
            return f"split-sha256:{h.hexdigest()}"
        return self.primary.fingerprint

    @property
    def hash_method(self) -> str:
        if self.is_split:
            return "split_composite"
        return self.primary.hash_method

    @property
    def physical_key(self) -> Optional[str]:
        if self.is_split:
            keys = [s.inode_key for s in self.shards]
            if any(k is None for k in keys):
                return None
            return "split:" + "|".join(k for k in keys if k is not None)
        return self.primary.inode_key


def sanitize_text(value: str, max_len: int = MAX_STRING_CAPTURE_CHARS) -> str:
    """Strip control/ANSI sequences from untrusted filenames and GGUF metadata."""
    cleaned = CONTROL_CHAR_RE.sub(" ", value).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len]
    return cleaned


def sanitize_filename(name: str, fallback: str = "model.gguf") -> str:
    """Produce a safe single-component filename for suggested reference paths."""
    base = name.replace("\\", "/").split("/")[-1]
    base = UNSAFE_FILENAME_RE.sub("_", base).strip(" .")
    if not base or base in (".", ".."):
        base = fallback
    if len(base) > 160:
        stem, dot, ext = base.rpartition(".")
        if dot and len(ext) <= 12:
            base = stem[: 160 - len(ext) - 1] + "." + ext
        else:
            base = base[:160]
    return base


def has_path_traversal_token(raw_ref: str) -> bool:
    """Check untrusted relative names/refs for traversal or control characters."""
    if not raw_ref or "\x00" in raw_ref:
        return True
    if raw_ref.startswith(("/", "\\")):
        return True
    # Windows drive prefix (e.g. C:\ or C:foo)
    if len(raw_ref) >= 2 and raw_ref[1] == ":" and raw_ref[0].isalpha():
        return True
    parts = re.split(r"[/\\]", raw_ref)
    return any(part == ".." for part in parts)


def is_within_root(candidate: Path, resolved_root: Path) -> bool:
    """Case-safe root containment check (works on Linux and Windows)."""
    norm_cand = Path(os.path.normcase(os.path.normpath(str(candidate))))
    norm_root = Path(os.path.normcase(os.path.normpath(str(resolved_root))))
    try:
        norm_cand.relative_to(norm_root)
        return True
    except ValueError:
        return False


def resolve_within_root(path: Path, resolved_root: Path) -> Path:
    """Resolve symlinks and verify containment inside ``resolved_root``.

    Fails closed with SYMLINK_ESCAPE if either the lexical/non-strict resolved
    target or the strict realpath lies outside ``resolved_root``.
    """
    if ".." in path.parts:
        raise ScanRejectError(
            "PATH_TRAVERSAL",
            "Path contains parent-directory traversal component ('..').",
            str(path),
        )

    # First check non-strict resolution so dangling escapes report SYMLINK_ESCAPE
    # rather than leaking existence information via BROKEN_SYMLINK.
    try:
        nonstrict = Path(os.path.realpath(path, strict=False))
    except OSError as exc:
        raise ScanRejectError("UNREADABLE", f"Could not resolve path: {exc.strerror or exc}", str(path)) from exc

    if not is_within_root(nonstrict, resolved_root):
        raise ScanRejectError(
            "SYMLINK_ESCAPE",
            "Resolved target lies outside configured cache root.",
            str(path),
        )

    # Strict resolution catches loops, broken symlinks, and permission errors.
    try:
        resolved = Path(os.path.realpath(path, strict=True))
    except OSError as exc:
        if exc.errno == errno.ELOOP or getattr(exc, "winerror", None) == 1921:
            raise ScanRejectError("SYMLINK_LOOP", "Symlink resolves in a loop.", str(path)) from exc
        if exc.errno == errno.ENOENT:
            if path.is_symlink():
                raise ScanRejectError("BROKEN_SYMLINK", "Symlink target does not exist.", str(path)) from exc
            raise ScanRejectError("MISSING_BLOB", "Referenced file does not exist.", str(path)) from exc
        raise ScanRejectError("UNREADABLE", f"Cannot access path: {exc.strerror or exc}", str(path)) from exc

    if not is_within_root(resolved, resolved_root):
        raise ScanRejectError(
            "SYMLINK_ESCAPE",
            "Resolved target lies outside configured cache root.",
            str(path),
        )
    return resolved


def open_regular_readonly(resolved_path: Path, resolved_root: Path, display_path: str):
    """Safely open a regular file read-only without following a swapped final symlink."""
    if not is_within_root(resolved_path, resolved_root):
        raise ScanRejectError(
            "SYMLINK_ESCAPE",
            "File target lies outside configured cache root.",
            display_path,
        )

    try:
        lst = os.lstat(str(resolved_path))
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            raise ScanRejectError("MISSING_BLOB", "File disappeared before opening.", display_path) from exc
        raise ScanRejectError("UNREADABLE", f"Cannot stat file: {exc.strerror or exc}", display_path) from exc
    if stat.S_ISLNK(lst.st_mode):
        raise ScanRejectError("SYMLINK_ESCAPE", "Refused to follow unexpected symlink at open time.", display_path)
    if not stat.S_ISREG(lst.st_mode):
        raise ScanRejectError("NOT_REGULAR_FILE", "Target is not a regular file.", display_path)

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(str(resolved_path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP or getattr(exc, "winerror", None) == 1921:
            raise ScanRejectError(
                "SYMLINK_ESCAPE",
                "Refused to follow unexpected symlink at open time.",
                display_path,
            ) from exc
        if exc.errno == errno.ENOENT:
            raise ScanRejectError("MISSING_BLOB", "File disappeared before opening.", display_path) from exc
        raise ScanRejectError("UNREADABLE", f"Cannot open file: {exc.strerror or exc}", display_path) from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            raise ScanRejectError("NOT_REGULAR_FILE", "Target is not a regular file.", display_path)
        return os.fdopen(fd, "rb"), st
    except ScanRejectError:
        raise
    except OSError as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        raise ScanRejectError("UNREADABLE", f"Cannot inspect file handle: {exc.strerror or exc}", display_path) from exc


def _read_exact(fp, count: int, display_path: str) -> bytes:
    data = fp.read(count)
    if len(data) != count:
        raise ScanRejectError(
            "TRUNCATED_GGUF",
            f"Unexpected end of file while reading GGUF header (needed {count} bytes, got {len(data)}).",
            display_path,
        )
    return data


def _read_gguf_string(
    fp,
    file_size: int,
    budget: list[int],
    display_path: str,
    capture: bool,
) -> Optional[str]:
    raw_len = _read_exact(fp, 8, display_path)
    budget[0] -= 8
    (length,) = struct.unpack("<Q", raw_len)
    if length > MAX_STRING_SKIP_BYTES:
        raise ScanRejectError(
            "SUSPICIOUS_GGUF_HEADER",
            f"GGUF metadata string length ({length}) exceeds safe limit.",
            display_path,
        )
    pos = fp.tell()
    if pos + length > file_size:
        raise ScanRejectError(
            "TRUNCATED_GGUF",
            "GGUF metadata string extends beyond end of file.",
            display_path,
        )
    if budget[0] - length < 0:
        # Stop scanning politely without rejecting valid huge-template files.
        return None
    budget[0] -= length
    if capture:
        read_len = min(length, MAX_STRING_CAPTURE_CHARS * 4)
        raw = _read_exact(fp, read_len, display_path)
        if length > read_len:
            fp.seek(length - read_len, os.SEEK_CUR)
        return sanitize_text(raw.decode("utf-8", errors="replace"))
    fp.seek(length, os.SEEK_CUR)
    return ""


def _skip_gguf_value(
    fp,
    vtype: int,
    file_size: int,
    budget: list[int],
    display_path: str,
    depth: int = 0,
) -> bool:
    """Skip a single GGUF metadata value safely. Returns False if budget exhausted."""
    if depth > MAX_ARRAY_DEPTH:
        raise ScanRejectError(
            "SUSPICIOUS_GGUF_HEADER",
            "GGUF metadata array nesting exceeds safe depth.",
            display_path,
        )
    if vtype in GGUF_SCALAR_SIZES:
        size = GGUF_SCALAR_SIZES[vtype]
        if fp.tell() + size > file_size:
            raise ScanRejectError(
                "TRUNCATED_GGUF",
                "GGUF metadata scalar extends beyond end of file.",
                display_path,
            )
        if budget[0] < size:
            return False
        budget[0] -= size
        fp.seek(size, os.SEEK_CUR)
        return True

    if vtype == GGUF_TYPE_STRING:
        res = _read_gguf_string(fp, file_size, budget, display_path, capture=False)
        return res is not None

    if vtype == GGUF_TYPE_ARRAY:
        raw_hdr = _read_exact(fp, 12, display_path)
        budget[0] -= 12
        elem_type, count = struct.unpack("<IQ", raw_hdr)
        if count > MAX_ARRAY_ELEMENTS:
            raise ScanRejectError(
                "SUSPICIOUS_GGUF_HEADER",
                f"GGUF metadata array length ({count}) exceeds safe limit.",
                display_path,
            )
        if elem_type in GGUF_SCALAR_SIZES:
            total = count * GGUF_SCALAR_SIZES[elem_type]
            if fp.tell() + total > file_size:
                raise ScanRejectError(
                    "TRUNCATED_GGUF",
                    "GGUF metadata array extends beyond end of file.",
                    display_path,
                )
            if total > budget[0]:
                # Still valid within file bounds; stop scanning further KVs.
                return False
            budget[0] -= total
            fp.seek(total, os.SEEK_CUR)
            return True
        if elem_type in (GGUF_TYPE_STRING, GGUF_TYPE_ARRAY):
            # Minimum bytes per element is 8 (string length) or 12 (sub-array header).
            min_elem = 8 if elem_type == GGUF_TYPE_STRING else 12
            if fp.tell() + count * min_elem > file_size:
                raise ScanRejectError(
                    "TRUNCATED_GGUF",
                    "GGUF metadata array extends beyond end of file.",
                    display_path,
                )
            for _ in range(count):
                if budget[0] <= 0:
                    return False
                if not _skip_gguf_value(fp, elem_type, file_size, budget, display_path, depth + 1):
                    return False
            return True
        raise ScanRejectError(
            "CORRUPT_GGUF_HEADER",
            f"Unknown GGUF metadata array element type: {elem_type}.",
            display_path,
        )

    raise ScanRejectError(
        "CORRUPT_GGUF_HEADER",
        f"Unknown GGUF metadata value type: {vtype}.",
        display_path,
    )


def parse_gguf_header(fp, file_size: int, display_path: str) -> GGUFHeader:
    """Parse minimal GGUF v2/v3 header with strict bounds using struct only."""
    fp.seek(0)
    prefix = fp.read(24)
    if len(prefix) < 4:
        if prefix and not GGUF_MAGIC.startswith(prefix):
            raise ScanRejectError("INVALID_GGUF_MAGIC", "File does not start with GGUF magic bytes.", display_path)
        raise ScanRejectError("TRUNCATED_GGUF", f"File is truncated ({len(prefix)} bytes).", display_path)

    magic = prefix[:4]
    if magic != GGUF_MAGIC:
        raise ScanRejectError("INVALID_GGUF_MAGIC", "File does not start with GGUF magic bytes.", display_path)

    if len(prefix) < 24:
        raise ScanRejectError(
            "TRUNCATED_GGUF",
            f"GGUF header is truncated ({len(prefix)} of 24 required bytes).",
            display_path,
        )

    version, tensor_count, kv_count = struct.unpack("<IQQ", prefix[4:24])
    if version not in GGUF_SUPPORTED_VERSIONS:
        raise ScanRejectError(
            "UNSUPPORTED_GGUF_VERSION",
            f"Unsupported GGUF version {version} (expected 2 or 3).",
            display_path,
        )
    if tensor_count > MAX_TENSOR_COUNT_SANITY or kv_count > MAX_KV_COUNT_SANITY:
        raise ScanRejectError(
            "SUSPICIOUS_GGUF_HEADER",
            "GGUF header declares implausibly large tensor or metadata counts.",
            display_path,
        )
    # Every GGUF KV entry requires at least 8 (key len) + 4 (type) + 1 (value) = 13 bytes.
    if kv_count > 0 and (24 + kv_count * 13) > file_size:
        raise ScanRejectError(
            "TRUNCATED_GGUF",
            f"GGUF header declares {kv_count} metadata entries, exceeding file size ({file_size} bytes).",
            display_path,
        )

    header = GGUFHeader(version=version, tensor_count=tensor_count, kv_count=kv_count)
    budget = [MAX_METADATA_BYTES]
    scan_limit = min(kv_count, MAX_KV_SCAN_ENTRIES)

    for _ in range(scan_limit):
        if budget[0] < 12:
            header.metadata_truncated = True
            break
        key = _read_gguf_string(fp, file_size, budget, display_path, capture=True)
        if key is None:
            header.metadata_truncated = True
            break
        raw_vtype = _read_exact(fp, 4, display_path)
        budget[0] -= 4
        (vtype,) = struct.unpack("<I", raw_vtype)

        if key == "general.architecture" and vtype == GGUF_TYPE_STRING:
            val = _read_gguf_string(fp, file_size, budget, display_path, capture=True)
            if val is None:
                header.metadata_truncated = True
                break
            header.architecture = val or None
        elif key == "general.name" and vtype == GGUF_TYPE_STRING:
            val = _read_gguf_string(fp, file_size, budget, display_path, capture=True)
            if val is None:
                header.metadata_truncated = True
                break
            header.general_name = val or None
        elif key == "general.file_type" and vtype in (4, 5):  # UINT32 / INT32
            raw_ft = _read_exact(fp, 4, display_path)
            budget[0] -= 4
            fmt = "<I" if vtype == 4 else "<i"
            (header.file_type,) = struct.unpack(fmt, raw_ft)
        else:
            if not _skip_gguf_value(fp, vtype, file_size, budget, display_path):
                header.metadata_truncated = True
                break

        if header.architecture is not None and header.general_name is not None and header.file_type is not None:
            break

    if kv_count > scan_limit:
        header.metadata_truncated = True

    return header


def compute_fingerprint(fp, file_size: int, hash_mode: str) -> tuple[str, str]:
    """Return ``(fingerprint, hash_method)`` using full or sampled SHA-256."""
    use_full = hash_mode == "full" or (hash_mode == "auto" and file_size <= FULL_HASH_MAX_BYTES)
    h = hashlib.sha256()

    if use_full:
        fp.seek(0)
        while True:
            chunk = fp.read(HASH_STREAM_CHUNK)
            if not chunk:
                break
            h.update(chunk)
        return f"sha256:{h.hexdigest()}", "sha256_full"

    # Sampled fingerprint: size + head/middle/tail chunks (fast for 20+ GB files).
    h.update(struct.pack("<Q", file_size))
    offsets = [0]
    if file_size > SAMPLE_CHUNK_BYTES:
        mid = max(0, (file_size // 2) - (SAMPLE_CHUNK_BYTES // 2))
        tail = max(0, file_size - SAMPLE_CHUNK_BYTES)
        offsets.extend([mid, tail])
    for offset in offsets:
        fp.seek(offset)
        h.update(fp.read(SAMPLE_CHUNK_BYTES))
    return f"sampled-sha256:{h.hexdigest()}", "sha256_sampled_3x4m"


def validate_gguf_file(
    source: str,
    role: str,
    source_ref: str,
    entry_path: Path,
    resolved_root: Path,
    hash_mode: str,
    declared_sha256: Optional[str] = None,
    expected_size: Optional[int] = None,
    part: Optional[int] = None,
    total_parts: Optional[int] = None,
) -> ValidatedFile:
    """Validate path safety, regular-file status, GGUF header, and fingerprint."""
    display_path = str(entry_path)
    resolved_path = resolve_within_root(entry_path, resolved_root)
    fp, st = open_regular_readonly(resolved_path, resolved_root, display_path)
    try:
        file_size = st.st_size
        if expected_size is not None:
            if file_size < expected_size:
                raise ScanRejectError(
                    "TRUNCATED_GGUF",
                    f"File size ({file_size}) is smaller than manifest declared size ({expected_size}).",
                    display_path,
                )
            if file_size > expected_size:
                raise ScanRejectError(
                    "SIZE_MISMATCH",
                    f"File size ({file_size}) does not match manifest declared size ({expected_size}).",
                    display_path,
                )
        header = parse_gguf_header(fp, file_size, display_path)
        fingerprint, hash_method = compute_fingerprint(fp, file_size, hash_mode)
    finally:
        fp.close()

    digest_verified: Optional[bool] = None
    if declared_sha256 is not None and hash_method == "sha256_full":
        digest_verified = fingerprint.lower() == declared_sha256.lower()

    return ValidatedFile(
        source=source,
        role=role,
        source_ref=source_ref,
        entry_path=display_path,
        resolved_path=str(resolved_path),
        size_bytes=file_size,
        st_dev=st.st_dev,
        st_ino=st.st_ino,
        st_nlink=st.st_nlink,
        header=header,
        fingerprint=fingerprint,
        hash_method=hash_method,
        declared_sha256=declared_sha256,
        digest_verified=digest_verified,
        part=part,
        total_parts=total_parts,
    )


def _is_mmproj_name(filename: str) -> bool:
    lower = filename.lower()
    return lower.startswith("mmproj") or "-mmproj" in lower or ".mmproj" in lower or "_mmproj" in lower


def _parse_split_name(filename: str) -> Optional[tuple[str, int, int]]:
    match = SPLIT_GGUF_RE.match(filename)
    if not match:
        return None
    base = match.group("base")
    part = int(match.group("part"))
    total = int(match.group("total"))
    return base, part, total


def _iter_dir_safe(
    source: str,
    root: Path,
    resolved_root: Path,
    rejected: list[dict[str, str]],
) -> list[tuple[Path, str]]:
    """Walk directory tree without following directory symlinks.

    Returns list of ``(file_path, parent_rel_key)`` while recording any symlinked
    directories that escape ``resolved_root`` or unreadable subdirectories.
    """
    files: list[tuple[Path, str]] = []
    stack: list[Path] = [root]

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            rejected.append(
                {
                    "source": source,
                    "path": str(current),
                    "reason_code": "UNREADABLE",
                    "detail": f"Cannot list directory: {exc.strerror or exc}",
                }
            )
            continue

        for entry in entries:
            entry_path = Path(entry.path)
            if has_path_traversal_token(entry.name):
                rejected.append(
                    {
                        "source": source,
                        "path": str(entry_path),
                        "reason_code": "PATH_TRAVERSAL",
                        "detail": "Directory entry name contains unsafe path characters.",
                    }
                )
                continue

            try:
                is_link = entry.is_symlink()
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError as exc:
                rejected.append(
                    {
                        "source": source,
                        "path": str(entry_path),
                        "reason_code": "UNREADABLE",
                        "detail": f"Cannot stat entry: {exc.strerror or exc}",
                    }
                )
                continue

            if is_dir:
                stack.append(entry_path)
                continue

            if is_link:
                # Reject escaping directory symlinks explicitly rather than silently skipping.
                try:
                    resolved = resolve_within_root(entry_path, resolved_root)
                except ScanRejectError as err:
                    rejected.append(
                        {
                            "source": source,
                            "path": str(entry_path),
                            "reason_code": err.reason_code,
                            "detail": err.detail,
                        }
                    )
                    continue
                if resolved.is_dir():
                    # Do not recurse into symlinked directories (avoids cycles/duplicate walks).
                    continue

            files.append((entry_path, str(current)))

    return files


def _collect_gguf_group(
    source: str,
    group_label_prefix: str,
    gguf_paths: list[Path],
    resolved_root: Path,
    hash_mode: str,
    models: list[ModelRecord],
    unattached_companions: list[ValidatedFile],
    rejected: list[dict[str, str]],
    next_id: list[int],
) -> None:
    """Validate GGUF files in a single directory, group split shards, and pair mmproj files."""
    by_dir: dict[Path, list[Path]] = {}
    for p in sorted(gguf_paths):
        by_dir.setdefault(p.parent, []).append(p)

    for folder, paths in sorted(by_dir.items(), key=lambda kv: str(kv[0])):
        valid_mmproj: list[ValidatedFile] = []
        mmproj_warnings: list[str] = []
        singles: list[Path] = []
        split_buckets: dict[tuple[str, int], list[tuple[int, Path]]] = {}

        for p in paths:
            if _is_mmproj_name(p.name):
                rel_ref = f"{group_label_prefix}/{p.name}" if group_label_prefix else p.name
                try:
                    vf = validate_gguf_file(source, "mmproj", rel_ref, p, resolved_root, hash_mode)
                    valid_mmproj.append(vf)
                except ScanRejectError as err:
                    rejected.append(
                        {
                            "source": source,
                            "path": str(p),
                            "reason_code": err.reason_code,
                            "detail": err.detail,
                        }
                    )
                    mmproj_warnings.append(f"Skipped companion {sanitize_filename(p.name)}: {err.reason_code}")
                continue

            split_info = _parse_split_name(p.name)
            if split_info is not None:
                base, part, total = split_info
                if total < 2 or part < 1 or part > total:
                    rejected.append(
                        {
                            "source": source,
                            "path": str(p),
                            "reason_code": "INVALID_SPLIT_SHARD_INDEX",
                            "detail": f"Invalid split shard index {part}-of-{total}.",
                        }
                    )
                    continue
                split_buckets.setdefault((base.lower(), total), []).append((part, p))
            else:
                singles.append(p)

        dir_models: list[ModelRecord] = []

        # Single-file models
        for p in singles:
            rel_ref = f"{group_label_prefix}/{p.name}" if group_label_prefix else p.name
            try:
                vf = validate_gguf_file(source, "model", rel_ref, p, resolved_root, hash_mode)
            except ScanRejectError as err:
                rejected.append(
                    {
                        "source": source,
                        "path": str(p),
                        "reason_code": err.reason_code,
                        "detail": err.detail,
                    }
                )
                continue
            mid = f"mod-{next_id[0]}"
            next_id[0] += 1
            display = vf.header.general_name or p.stem
            dir_models.append(
                ModelRecord(
                    id=mid,
                    display_name=sanitize_text(display),
                    source=source,
                    source_ref=rel_ref,
                    primary=vf,
                )
            )

        # Split GGUF models
        for (base_lower, total), items in sorted(split_buckets.items()):
            seen_parts: dict[int, Path] = {}
            duplicate_part = False
            for part, p in sorted(items, key=lambda pair: (pair[0], str(pair[1]))):
                if part in seen_parts:
                    rejected.append(
                        {
                            "source": source,
                            "path": str(p),
                            "reason_code": "DUPLICATE_SPLIT_SHARD",
                            "detail": f"Duplicate shard index {part}-of-{total} for '{base_lower}'.",
                        }
                    )
                    duplicate_part = True
                    break
                seen_parts[part] = p
            if duplicate_part:
                continue

            missing = [idx for idx in range(1, total + 1) if idx not in seen_parts]
            if missing:
                first_path = next(iter(seen_parts.values()))
                rejected.append(
                    {
                        "source": source,
                        "path": str(first_path),
                        "reason_code": "INCOMPLETE_SPLIT_SHARDS",
                        "detail": (
                            f"Split model '{base_lower}' is missing shard(s) "
                            + ", ".join(f"{m:05d}-of-{total:05d}" for m in missing)
                            + "."
                        ),
                    }
                )
                continue

            validated_shards: list[ValidatedFile] = []
            shard_failed = False
            for part in range(1, total + 1):
                p = seen_parts[part]
                rel_ref = f"{group_label_prefix}/{p.name}" if group_label_prefix else p.name
                try:
                    vf = validate_gguf_file(
                        source,
                        "shard",
                        rel_ref,
                        p,
                        resolved_root,
                        hash_mode,
                        part=part,
                        total_parts=total,
                    )
                    validated_shards.append(vf)
                except ScanRejectError as err:
                    rejected.append(
                        {
                            "source": source,
                            "path": str(p),
                            "reason_code": err.reason_code,
                            "detail": err.detail,
                        }
                    )
                    shard_failed = True
                    break

            if shard_failed or len(validated_shards) != total:
                continue

            primary = validated_shards[0]
            mid = f"mod-{next_id[0]}"
            next_id[0] += 1
            split_stem = _parse_split_name(Path(primary.entry_path).name)
            fallback_name = split_stem[0] if split_stem else Path(primary.entry_path).stem
            display = primary.header.general_name or fallback_name
            dir_models.append(
                ModelRecord(
                    id=mid,
                    display_name=sanitize_text(display),
                    source=source,
                    source_ref=primary.source_ref,
                    primary=primary,
                    shards=validated_shards,
                )
            )

        # Pair companion mmproj files with sibling model(s) in the same folder.
        if valid_mmproj:
            if dir_models:
                for rec in dir_models:
                    rec.companions.extend(valid_mmproj)
                    rec.companion_warnings.extend(mmproj_warnings)
            else:
                unattached_companions.extend(valid_mmproj)
        elif mmproj_warnings and dir_models:
            for rec in dir_models:
                rec.companion_warnings.extend(mmproj_warnings)

        models.extend(dir_models)


def _resolve_ollama_blob(
    digest: str,
    blobs_dir: Path,
    resolved_root: Path,
    manifest_path: Path,
) -> tuple[Path, str]:
    match = DIGEST_RE.match(digest.strip()) if isinstance(digest, str) else None
    if not match:
        raise ScanRejectError(
            "INVALID_DIGEST",
            f"Ollama layer digest is invalid or unsafe: {sanitize_text(str(digest), 80)!r}.",
            str(manifest_path),
        )
    hex_digest = match.group(1).lower()
    blob_path = blobs_dir / f"sha256-{hex_digest}"
    if not blob_path.exists() and not blob_path.is_symlink():
        raise ScanRejectError(
            "MISSING_BLOB",
            f"Referenced Ollama blob sha256-{hex_digest[:12]}... is missing.",
            str(blob_path),
        )
    # resolve_within_root checks symlink escapes, loops, and broken symlinks.
    resolve_within_root(blob_path, resolved_root)
    return blob_path, f"sha256:{hex_digest}"


def scan_ollama_root(
    root: Path,
    resolved_root: Path,
    hash_mode: str,
    models: list[ModelRecord],
    rejected: list[dict[str, str]],
    next_id: list[int],
) -> None:
    manifests_dir = resolved_root / "manifests"
    blobs_dir = resolved_root / "blobs"
    if not manifests_dir.exists() and not manifests_dir.is_symlink():
        return
    try:
        resolved_manifests = resolve_within_root(manifests_dir, resolved_root)
    except ScanRejectError as err:
        rejected.append(
            {
                "source": "ollama",
                "path": str(manifests_dir),
                "reason_code": err.reason_code,
                "detail": err.detail,
            }
        )
        return
    if not resolved_manifests.is_dir():
        rejected.append(
            {
                "source": "ollama",
                "path": str(manifests_dir),
                "reason_code": "NOT_A_DIRECTORY",
                "detail": "Ollama manifests path is not a directory.",
            }
        )
        return

    entries = _iter_dir_safe("ollama", resolved_manifests, resolved_root, rejected)
    for manifest_path, _ in entries:
        # Resolve & open manifest safely (fail closed on symlink escape / non-regular).
        try:
            resolved_manifest = resolve_within_root(manifest_path, resolved_root)
            fp, st = open_regular_readonly(resolved_manifest, resolved_root, str(manifest_path))
            try:
                if st.st_size > MAX_MANIFEST_BYTES:
                    raise ScanRejectError(
                        "MANIFEST_TOO_LARGE",
                        f"Ollama manifest exceeds {MAX_MANIFEST_BYTES} bytes.",
                        str(manifest_path),
                    )
                raw = fp.read(MAX_MANIFEST_BYTES + 1)
                if len(raw) > MAX_MANIFEST_BYTES:
                    raise ScanRejectError(
                        "MANIFEST_TOO_LARGE",
                        f"Ollama manifest exceeds {MAX_MANIFEST_BYTES} bytes.",
                        str(manifest_path),
                    )
            finally:
                fp.close()
        except ScanRejectError as err:
            rejected.append(
                {
                    "source": "ollama",
                    "path": str(manifest_path),
                    "reason_code": err.reason_code,
                    "detail": err.detail,
                }
            )
            continue

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            rejected.append(
                {
                    "source": "ollama",
                    "path": str(manifest_path),
                    "reason_code": "INVALID_MANIFEST_JSON",
                    "detail": f"Manifest is not valid UTF-8 JSON: {sanitize_text(str(exc), 120)}.",
                }
            )
            continue

        if not isinstance(data, dict) or not isinstance(data.get("layers"), list):
            rejected.append(
                {
                    "source": "ollama",
                    "path": str(manifest_path),
                    "reason_code": "INVALID_MANIFEST_SCHEMA",
                    "detail": "Manifest JSON must be an object containing a 'layers' list.",
                }
            )
            continue

        model_layers: list[dict[str, Any]] = []
        companion_layers: list[tuple[str, dict[str, Any]]] = []
        for layer in data["layers"]:
            if not isinstance(layer, dict):
                continue
            media_type = layer.get("mediaType")
            if media_type == OLLAMA_MODEL_MEDIA_TYPE:
                model_layers.append(layer)
            elif media_type in OLLAMA_PROJECTOR_MEDIA_TYPES:
                companion_layers.append(("projector", layer))
            elif media_type in OLLAMA_ADAPTER_MEDIA_TYPES:
                companion_layers.append(("adapter", layer))

        if not model_layers:
            rejected.append(
                {
                    "source": "ollama",
                    "path": str(manifest_path),
                    "reason_code": "NO_MODEL_LAYER",
                    "detail": f"Manifest contains no '{OLLAMA_MODEL_MEDIA_TYPE}' layer.",
                }
            )
            continue

        if len(model_layers) > 1:
            rejected.append(
                {
                    "source": "ollama",
                    "path": str(manifest_path),
                    "reason_code": "INVALID_MANIFEST_SCHEMA",
                    "detail": f"Manifest contains {len(model_layers)} model layers (expected 1).",
                }
            )
            continue

        # Friendly Ollama ref derived from manifests/<registry>/<namespace>/<model>/<tag>
        rel_parts = manifest_path.relative_to(resolved_manifests).parts
        if len(rel_parts) >= 2:
            source_ref = "/".join(rel_parts[:-1]) + ":" + rel_parts[-1]
        else:
            source_ref = "/".join(rel_parts)

        short_name = source_ref
        if short_name.startswith("registry.ollama.ai/library/"):
            short_name = short_name[len("registry.ollama.ai/library/") :]
        elif short_name.startswith("registry.ollama.ai/"):
            short_name = short_name[len("registry.ollama.ai/") :]

        m_layer = model_layers[0]
        raw_size = m_layer.get("size")
        expected_size = raw_size if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0 else None

        try:
            blob_path, norm_digest = _resolve_ollama_blob(m_layer.get("digest"), blobs_dir, resolved_root, manifest_path)
            primary = validate_gguf_file(
                "ollama",
                "model",
                source_ref,
                blob_path,
                resolved_root,
                hash_mode,
                declared_sha256=norm_digest,
                expected_size=expected_size,
            )
        except ScanRejectError as err:
            rejected.append(
                {
                    "source": "ollama",
                    "path": err.path or str(manifest_path),
                    "reason_code": err.reason_code,
                    "detail": err.detail,
                }
            )
            continue

        companions: list[ValidatedFile] = []
        companion_warnings: list[str] = []
        for comp_role, c_layer in companion_layers:
            c_raw_size = c_layer.get("size")
            c_expected = (
                c_raw_size if isinstance(c_raw_size, int) and not isinstance(c_raw_size, bool) and c_raw_size >= 0 else None
            )
            try:
                c_blob, c_digest = _resolve_ollama_blob(c_layer.get("digest"), blobs_dir, resolved_root, manifest_path)
                c_file = validate_gguf_file(
                    "ollama",
                    comp_role,
                    c_digest,
                    c_blob,
                    resolved_root,
                    hash_mode,
                    declared_sha256=c_digest,
                    expected_size=c_expected,
                )
                companions.append(c_file)
            except ScanRejectError as err:
                rejected.append(
                    {
                        "source": "ollama",
                        "path": err.path or str(manifest_path),
                        "reason_code": err.reason_code,
                        "detail": err.detail,
                    }
                )
                companion_warnings.append(f"Skipped {comp_role} layer: {err.reason_code}")

        mid = f"mod-{next_id[0]}"
        next_id[0] += 1
        models.append(
            ModelRecord(
                id=mid,
                display_name=sanitize_text(short_name or primary.header.general_name or source_ref),
                source="ollama",
                source_ref=source_ref,
                primary=primary,
                companions=companions,
                companion_warnings=companion_warnings,
            )
        )


def scan_lmstudio_root(
    root: Path,
    resolved_root: Path,
    hash_mode: str,
    models: list[ModelRecord],
    unattached_companions: list[ValidatedFile],
    rejected: list[dict[str, str]],
    next_id: list[int],
) -> None:
    entries = _iter_dir_safe("lmstudio", resolved_root, resolved_root, rejected)
    by_folder: dict[Path, list[Path]] = {}
    for entry_path, _ in entries:
        if entry_path.name.lower().endswith(".gguf"):
            by_folder.setdefault(entry_path.parent, []).append(entry_path)

    for folder, paths in sorted(by_folder.items(), key=lambda kv: str(kv[0])):
        try:
            rel_prefix = folder.relative_to(resolved_root).as_posix()
        except ValueError:
            rel_prefix = ""
        if rel_prefix == ".":
            rel_prefix = ""
        _collect_gguf_group(
            "lmstudio",
            rel_prefix,
            paths,
            resolved_root,
            hash_mode,
            models,
            unattached_companions,
            rejected,
            next_id,
        )


def scan_hf_root(
    root: Path,
    resolved_root: Path,
    hash_mode: str,
    models: list[ModelRecord],
    unattached_companions: list[ValidatedFile],
    rejected: list[dict[str, str]],
    next_id: list[int],
) -> None:
    try:
        with os.scandir(resolved_root) as it:
            repo_entries = sorted(it, key=lambda e: e.name)
    except OSError as exc:
        rejected.append(
            {
                "source": "huggingface",
                "path": str(resolved_root),
                "reason_code": "ROOT_UNREADABLE",
                "detail": f"Cannot list Hugging Face cache root: {exc.strerror or exc}",
            }
        )
        return

    for repo_entry in repo_entries:
        if not repo_entry.name.startswith("models--"):
            continue
        repo_path = Path(repo_entry.path)
        if has_path_traversal_token(repo_entry.name):
            rejected.append(
                {
                    "source": "huggingface",
                    "path": str(repo_path),
                    "reason_code": "PATH_TRAVERSAL",
                    "detail": "Hugging Face repo directory name contains unsafe characters.",
                }
            )
            continue
        try:
            resolved_repo = resolve_within_root(repo_path, resolved_root)
        except ScanRejectError as err:
            rejected.append(
                {
                    "source": "huggingface",
                    "path": str(repo_path),
                    "reason_code": err.reason_code,
                    "detail": err.detail,
                }
            )
            continue

        if not resolved_repo.is_dir():
            continue

        snapshots_dir = resolved_repo / "snapshots"
        if not snapshots_dir.exists() and not snapshots_dir.is_symlink():
            continue
        try:
            resolved_snapshots = resolve_within_root(snapshots_dir, resolved_root)
        except ScanRejectError as err:
            rejected.append(
                {
                    "source": "huggingface",
                    "path": str(snapshots_dir),
                    "reason_code": err.reason_code,
                    "detail": err.detail,
                }
            )
            continue
        if not resolved_snapshots.is_dir():
            rejected.append(
                {
                    "source": "huggingface",
                    "path": str(snapshots_dir),
                    "reason_code": "NOT_A_DIRECTORY",
                    "detail": "Hugging Face snapshots path is not a directory.",
                }
            )
            continue

        repo_id = repo_entry.name[len("models--") :].replace("--", "/")
        snap_entries = _iter_dir_safe("huggingface", resolved_snapshots, resolved_root, rejected)
        by_folder: dict[Path, list[Path]] = {}
        for entry_path, _ in snap_entries:
            if entry_path.name.lower().endswith(".gguf"):
                by_folder.setdefault(entry_path.parent, []).append(entry_path)

        for folder, paths in sorted(by_folder.items(), key=lambda kv: str(kv[0])):
            try:
                rel_snap = folder.relative_to(resolved_snapshots).as_posix()
            except ValueError:
                rel_snap = ""
            prefix = f"{repo_id}@{rel_snap}" if rel_snap and rel_snap != "." else repo_id
            _collect_gguf_group(
                "huggingface",
                prefix,
                paths,
                resolved_root,
                hash_mode,
                models,
                unattached_companions,
                rejected,
                next_id,
            )


def detect_root_source(path: Path) -> tuple[str, Path]:
    """Infer cache type for a root supplied via ``--roots``."""
    if (path / "manifests").is_dir() or (path / "blobs").is_dir():
        return "ollama", path
    try:
        children = list(os.scandir(path))
    except OSError:
        return "lmstudio", path
    if any(c.name.startswith("models--") for c in children):
        return "huggingface", path
    hub_dir = path / "hub"
    if hub_dir.is_dir():
        try:
            if any(c.name.startswith("models--") for c in os.scandir(hub_dir)):
                return "huggingface", hub_dir
        except OSError:
            pass
    return "lmstudio", path


def default_cache_roots() -> list[tuple[str, Path]]:
    """Return standard Linux/macOS/Windows cache locations for all 3 tools."""
    roots: list[tuple[str, Path]] = []
    home = Path.home()
    userprofile = os.environ.get("USERPROFILE")
    win_home = Path(userprofile.strip()) if userprofile and userprofile.strip() else None

    # Ollama
    ollama_env = os.environ.get("OLLAMA_MODELS")
    if ollama_env and ollama_env.strip():
        roots.append(("ollama", Path(ollama_env.strip())))
    roots.append(("ollama", home / ".ollama" / "models"))
    if win_home:
        roots.append(("ollama", win_home / ".ollama" / "models"))

    # LM Studio
    roots.append(("lmstudio", home / ".lmstudio" / "models"))
    roots.append(("lmstudio", home / ".cache" / "lm-studio" / "models"))
    if win_home:
        roots.append(("lmstudio", win_home / ".lmstudio" / "models"))

    # Hugging Face Hub
    hf_home = os.environ.get("HF_HOME")
    if hf_home and hf_home.strip():
        roots.append(("huggingface", Path(hf_home.strip()) / "hub"))
    roots.append(("huggingface", home / ".cache" / "huggingface" / "hub"))
    if win_home:
        roots.append(("huggingface", win_home / ".cache" / "huggingface" / "hub"))

    return roots


def default_ref_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "Arcane" / "model-refs"
    return Path.home() / ".arcane" / "model-refs"


def _nearest_existing_dev(path: Path) -> Optional[int]:
    """Walk upward from ``path`` without creating anything to inspect st_dev."""
    cur = path
    while True:
        try:
            return os.stat(cur).st_dev
        except OSError:
            parent = cur.parent
            if parent == cur:
                return None
            cur = parent


def _suggest_link(src_dev: int, dst_dev: Optional[int], already_linked: bool) -> tuple[str, Optional[bool]]:
    if already_linked:
        return "already_linked", True
    if dst_dev is None:
        return "symlink", None
    if src_dev == dst_dev:
        return "hardlink", True
    return "symlink", False


def _canonical_sort_key_model(rec: ModelRecord) -> tuple[int, int, str]:
    nlink = min(s.st_nlink for s in rec.shards) if rec.shards else rec.primary.st_nlink
    return (-nlink, SOURCE_PRIORITY.get(rec.source, 99), rec.primary.resolved_path)


def _canonical_sort_key_companion(vf: ValidatedFile) -> tuple[int, int, str]:
    return (-vf.st_nlink, SOURCE_PRIORITY.get(vf.source, 99), vf.resolved_path)


def _format_bytes_human(num_bytes: int) -> str:
    if num_bytes < 1000:
        return f"{num_bytes} B"
    for unit, div in (("GB", 1_000_000_000), ("MB", 1_000_000), ("KB", 1_000)):
        if num_bytes >= div:
            val = num_bytes / div
            return f"{val:.2f} {unit}" if val < 100 else f"{val:.1f} {unit}"
    return f"{num_bytes} B"


def _bytes_to_gb(num_bytes: int) -> float:
    return round(num_bytes / DECIMAL_GB, 9)


def scan_local_models(
    roots: Optional[list[tuple[str, Path]]] = None,
    ref_dir: Optional[Path] = None,
    hash_mode: str = "auto",
) -> dict[str, Any]:
    """Run a strictly read-only scan and return the structured JSON-serializable report."""
    configured = roots if roots is not None else default_cache_roots()
    target_ref_dir = ref_dir if ref_dir is not None else default_ref_dir()
    ref_dev = _nearest_existing_dev(target_ref_dir)

    roots_scanned: list[dict[str, Any]] = []
    models: list[ModelRecord] = []
    unattached_companions: list[ValidatedFile] = []
    rejected: list[dict[str, str]] = []
    next_id = [1]
    seen_roots: set[str] = set()

    for source, raw_root in configured:
        expanded = Path(os.path.expandvars(os.path.expanduser(str(raw_root))))
        if not expanded.exists() and not expanded.is_symlink():
            roots_scanned.append(
                {
                    "source": source,
                    "configured_path": str(raw_root),
                    "resolved_path": str(expanded),
                    "exists": False,
                    "status": "missing",
                }
            )
            continue

        try:
            resolved_root = Path(os.path.realpath(expanded, strict=True))
        except OSError as exc:
            roots_scanned.append(
                {
                    "source": source,
                    "configured_path": str(raw_root),
                    "resolved_path": str(expanded),
                    "exists": False,
                    "status": "unreadable",
                }
            )
            rejected.append(
                {
                    "source": source,
                    "path": str(raw_root),
                    "reason_code": "ROOT_UNREADABLE",
                    "detail": f"Cannot resolve cache root: {exc.strerror or exc}",
                }
            )
            continue

        if not resolved_root.is_dir():
            roots_scanned.append(
                {
                    "source": source,
                    "configured_path": str(raw_root),
                    "resolved_path": str(resolved_root),
                    "exists": True,
                    "status": "not_a_directory",
                }
            )
            rejected.append(
                {
                    "source": source,
                    "path": str(raw_root),
                    "reason_code": "NOT_A_DIRECTORY",
                    "detail": "Cache root is not a directory.",
                }
            )
            continue

        dedup_root_key = os.path.normcase(str(resolved_root))
        if dedup_root_key in seen_roots:
            continue
        seen_roots.add(dedup_root_key)

        roots_scanned.append(
            {
                "source": source,
                "configured_path": str(raw_root),
                "resolved_path": str(resolved_root),
                "exists": True,
                "status": "ok",
            }
        )

        if source == "ollama":
            scan_ollama_root(expanded, resolved_root, hash_mode, models, rejected, next_id)
        elif source == "huggingface":
            scan_hf_root(expanded, resolved_root, hash_mode, models, unattached_companions, rejected, next_id)
        else:
            scan_lmstudio_root(expanded, resolved_root, hash_mode, models, unattached_companions, rejected, next_id)

    # Deduplicate model entries by content fingerprint while tracking real physical copies.
    model_groups_map: dict[str, list[ModelRecord]] = {}
    for rec in models:
        model_groups_map.setdefault(rec.fingerprint, []).append(rec)

    duplicate_groups: list[dict[str, Any]] = []
    model_meta: dict[str, dict[str, Any]] = {}
    model_canonical_map: dict[str, ModelRecord] = {}
    group_counter = 1

    total_logical_bytes = 0
    total_unique_physical_bytes = 0
    total_reclaimable_bytes = 0
    seen_physical_files: dict[str, int] = {}

    def _register_physical(vf: ValidatedFile) -> None:
        key = vf.inode_key or f"path:{os.path.normcase(vf.resolved_path)}"
        if key not in seen_physical_files:
            seen_physical_files[key] = vf.size_bytes

    for rec in models:
        total_logical_bytes += rec.total_size_bytes
        if rec.shards:
            for shard in rec.shards:
                _register_physical(shard)
        else:
            _register_physical(rec.primary)
        for comp in rec.companions:
            _register_physical(comp)

    for comp in unattached_companions:
        total_logical_bytes += comp.size_bytes
        _register_physical(comp)

    total_unique_physical_bytes = sum(seen_physical_files.values())

    # Process model duplicate groups
    duplicate_model_entries = 0
    for fp_key, members in sorted(model_groups_map.items(), key=lambda kv: kv[1][0].id):
        members_sorted = sorted(members, key=_canonical_sort_key_model)
        canonical = members_sorted[0]
        canonical_phys = canonical.physical_key or f"path:{canonical.primary.resolved_path}"
        seen_phys_in_group: set[str] = {canonical_phys}
        reclaim_group = 0

        gid = f"dup-{group_counter}" if len(members_sorted) > 1 else None
        if gid is not None:
            group_counter += 1

        for idx, rec in enumerate(members_sorted):
            model_canonical_map[rec.id] = canonical
            if idx == 0:
                model_meta[rec.id] = {
                    "is_duplicate": False,
                    "already_linked_to_canonical": False,
                    "duplicate_group_id": gid,
                    "duplicate_of_id": None,
                    "reclaimable_bytes_if_linked": 0,
                }
            else:
                duplicate_model_entries += 1
                phys = rec.physical_key or f"path:{rec.primary.resolved_path}"
                already_linked = phys in seen_phys_in_group
                reclaim_bytes = 0 if already_linked else rec.model_size_bytes
                seen_phys_in_group.add(phys)
                reclaim_group += reclaim_bytes
                model_meta[rec.id] = {
                    "is_duplicate": True,
                    "already_linked_to_canonical": already_linked,
                    "duplicate_group_id": gid,
                    "duplicate_of_id": canonical.id,
                    "reclaimable_bytes_if_linked": reclaim_bytes,
                }

        if gid is not None:
            total_reclaimable_bytes += reclaim_group
            duplicate_groups.append(
                {
                    "group_id": gid,
                    "kind": "model",
                    "canonical_id": canonical.id,
                    "fingerprint": fp_key,
                    "hash_method": canonical.hash_method,
                    "size_bytes": canonical.model_size_bytes,
                    "copy_count": len(members_sorted),
                    "distinct_physical_copies": len(seen_phys_in_group),
                    "reclaimable_bytes_if_linked": reclaim_group,
                    "reclaimable_gb_if_linked": _bytes_to_gb(reclaim_group),
                    "members": [m.id for m in members_sorted],
                }
            )

    # Deduplicate companion files (mmproj/projector/adapter) globally by fingerprint + inode
    # so identical companion files across tools are never double-counted.
    comp_occurrences: list[tuple[str, ValidatedFile]] = []
    for rec in models:
        for comp in rec.companions:
            comp_occurrences.append((rec.id, comp))
    for i, comp in enumerate(unattached_companions, start=1):
        comp_occurrences.append((f"unattached-{i}", comp))

    comp_groups_map: dict[str, list[tuple[str, ValidatedFile]]] = {}
    for owner_id, comp in comp_occurrences:
        comp_groups_map.setdefault(comp.fingerprint, []).append((owner_id, comp))

    comp_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for fp_key, items in sorted(comp_groups_map.items()):
        items_sorted = sorted(items, key=lambda pair: _canonical_sort_key_companion(pair[1]))
        canonical_owner, canonical_comp = items_sorted[0]
        canonical_phys = canonical_comp.inode_key or f"path:{canonical_comp.resolved_path}"
        seen_phys_in_group = {canonical_phys}
        reclaim_group = 0
        gid = f"dup-{group_counter}" if len(items_sorted) > 1 else None
        if gid is not None:
            group_counter += 1

        # Deduplicate exact same (owner_id, resolved_path) if needed
        for idx, (owner_id, comp) in enumerate(items_sorted):
            phys = comp.inode_key or f"path:{comp.resolved_path}"
            if idx == 0:
                comp_meta[(owner_id, comp.entry_path)] = {
                    "is_duplicate": False,
                    "already_linked_to_canonical": False,
                    "duplicate_group_id": gid,
                    "reclaimable_bytes_if_linked": 0,
                    "canonical_path": canonical_comp.resolved_path,
                }
            else:
                already_linked = phys in seen_phys_in_group
                reclaim_bytes = 0 if already_linked else comp.size_bytes
                seen_phys_in_group.add(phys)
                reclaim_group += reclaim_bytes
                comp_meta[(owner_id, comp.entry_path)] = {
                    "is_duplicate": True,
                    "already_linked_to_canonical": already_linked,
                    "duplicate_group_id": gid,
                    "reclaimable_bytes_if_linked": reclaim_bytes,
                    "canonical_path": canonical_comp.resolved_path,
                }

        if gid is not None and len(seen_phys_in_group) >= 1:
            total_reclaimable_bytes += reclaim_group
            duplicate_groups.append(
                {
                    "group_id": gid,
                    "kind": "companion",
                    "canonical_id": canonical_owner,
                    "fingerprint": fp_key,
                    "hash_method": canonical_comp.hash_method,
                    "size_bytes": canonical_comp.size_bytes,
                    "copy_count": len(items_sorted),
                    "distinct_physical_copies": len(seen_phys_in_group),
                    "reclaimable_bytes_if_linked": reclaim_group,
                    "reclaimable_gb_if_linked": _bytes_to_gb(reclaim_group),
                    "members": [f"{owner}:{os.path.basename(c.entry_path)}" for owner, c in items_sorted],
                }
            )

    # Serialize models[] and build read-only zero-copy reference_plan[]
    models_out: list[dict[str, Any]] = []
    reference_plan: list[dict[str, Any]] = []

    for rec in models:
        meta = model_meta[rec.id]
        canonical = model_canonical_map[rec.id]

        comp_dicts: list[dict[str, Any]] = []
        comp_plans: list[dict[str, Any]] = []
        for comp in rec.companions:
            cm = comp_meta[(rec.id, comp.entry_path)]
            cd = comp.to_dict()
            cd.update(
                {
                    "is_duplicate": cm["is_duplicate"],
                    "already_linked_to_canonical": cm["already_linked_to_canonical"],
                    "duplicate_group_id": cm["duplicate_group_id"],
                    "reclaimable_bytes_if_linked": cm["reclaimable_bytes_if_linked"],
                }
            )
            comp_dicts.append(cd)
            c_ref_name = sanitize_filename(Path(comp.entry_path).name, fallback=f"{rec.id}-companion.gguf")
            if not c_ref_name.lower().endswith(".gguf"):
                c_ref_name += ".gguf"
            c_link, c_same_fs = _suggest_link(comp.st_dev, ref_dev, cm["already_linked_to_canonical"])
            comp_plans.append(
                {
                    "role": comp.role,
                    "ref_path": str(target_ref_dir / c_ref_name),
                    "source_path": comp.resolved_path,
                    "canonical_path": cm["canonical_path"],
                    "action": "read_only_plan",
                    "suggested_link_type": c_link,
                    "same_filesystem": c_same_fs,
                    "already_linked": cm["already_linked_to_canonical"],
                    "reclaimable_bytes": cm["reclaimable_bytes_if_linked"],
                }
            )

        models_out.append(
            {
                "id": rec.id,
                "display_name": rec.display_name,
                "source": rec.source,
                "source_ref": rec.source_ref,
                "role": "model",
                "architecture": rec.primary.header.architecture,
                "general_name": rec.primary.header.general_name,
                "gguf_version": rec.primary.header.version,
                "tensor_count": rec.primary.header.tensor_count,
                "kv_count": rec.primary.header.kv_count,
                "file_type": rec.primary.header.file_type,
                "is_split": rec.is_split,
                "shard_count": len(rec.shards) if rec.is_split else 1,
                "entry_path": rec.primary.entry_path,
                "resolved_path": rec.primary.resolved_path,
                "size_bytes": rec.model_size_bytes,
                "companion_size_bytes": rec.companion_size_bytes,
                "total_size_bytes": rec.total_size_bytes,
                "fingerprint": rec.fingerprint,
                "hash_method": rec.hash_method,
                "declared_sha256": rec.primary.declared_sha256,
                "inode_key": rec.physical_key,
                "is_duplicate": meta["is_duplicate"],
                "already_linked_to_canonical": meta["already_linked_to_canonical"],
                "duplicate_group_id": meta["duplicate_group_id"],
                "duplicate_of_id": meta["duplicate_of_id"],
                "reclaimable_bytes_if_linked": meta["reclaimable_bytes_if_linked"],
                "companions": comp_dicts,
                "companion_warnings": rec.companion_warnings,
                "shards": [s.to_dict() for s in rec.shards],
            }
        )

        # Suggested zero-copy ref_path (never created or modified on disk!)
        base_entry_name = Path(rec.primary.entry_path).name
        if base_entry_name.lower().endswith(".gguf"):
            safe_ref_name = sanitize_filename(base_entry_name, fallback=f"{rec.id}.gguf")
        else:
            safe_ref_name = sanitize_filename(rec.display_name, fallback=rec.id) + ".gguf"
        ref_path = target_ref_dir / safe_ref_name

        if meta["is_duplicate"]:
            link_type, same_fs = _suggest_link(
                rec.primary.st_dev,
                canonical.primary.st_dev,
                meta["already_linked_to_canonical"],
            )
            if meta["already_linked_to_canonical"]:
                reason = "Already shares the exact same file data on disk (0 extra bytes used)."
            elif link_type == "hardlink":
                reason = f"Identical copy of {canonical.id} on the same drive; hardlinking saves disk space without copying."
            else:
                reason = f"Identical copy of {canonical.id} on another drive; a symlink avoids duplicating weights."
        else:
            link_type, same_fs = _suggest_link(rec.primary.st_dev, ref_dev, False)
            if link_type == "hardlink":
                reason = "Unique model on the same drive; a hardlink creates a zero-copy reference."
            else:
                reason = "Unique model; a symlink creates a zero-copy reference without copying data."

        shard_plans: list[dict[str, Any]] = []
        if rec.is_split:
            for idx, shard in enumerate(rec.shards):
                c_shard = canonical.shards[idx] if idx < len(canonical.shards) else shard
                s_already = shard.inode_key is not None and shard.inode_key == c_shard.inode_key and meta["is_duplicate"]
                target_dev = c_shard.st_dev if meta["is_duplicate"] else ref_dev
                s_link, s_same_fs = _suggest_link(shard.st_dev, target_dev, s_already)
                s_name = sanitize_filename(Path(shard.entry_path).name, fallback=f"{rec.id}-part{shard.part}.gguf")
                shard_plans.append(
                    {
                        "part": shard.part,
                        "total_parts": shard.total_parts,
                        "ref_path": str(target_ref_dir / s_name),
                        "source_path": shard.resolved_path,
                        "canonical_path": c_shard.resolved_path,
                        "suggested_link_type": s_link,
                        "same_filesystem": s_same_fs,
                    }
                )

        reference_plan.append(
            {
                "model_id": rec.id,
                "display_name": rec.display_name,
                "role": "model",
                "ref_path": str(ref_path),
                "source_path": rec.primary.resolved_path,
                "canonical_path": canonical.primary.resolved_path,
                "action": "read_only_plan",
                "suggested_link_type": link_type,
                "same_filesystem": same_fs,
                "already_linked": meta["already_linked_to_canonical"],
                "reclaimable_bytes": meta["reclaimable_bytes_if_linked"],
                "reason": reason,
                "shards": shard_plans,
                "companions": comp_plans,
            }
        )

    unattached_out = [c.to_dict() for c in unattached_companions]
    reclaim_gb = _bytes_to_gb(total_reclaimable_bytes)
    unique_model_count = len(model_groups_map)

    return {
        "schema_version": SCHEMA_VERSION,
        "read_only": True,
        "modified_files": False,
        "hash_mode": hash_mode,
        "size_unit": "decimal_gb_1e9",
        "roots_scanned": roots_scanned,
        "summary": {
            "total_model_entries": len(models_out),
            "unique_model_count": unique_model_count,
            "duplicate_model_entries": duplicate_model_entries,
            "unattached_companion_count": len(unattached_out),
            "rejected_count": len(rejected),
            "total_logical_bytes": total_logical_bytes,
            "total_physical_unique_bytes": total_unique_physical_bytes,
            "total_reclaimable_bytes_if_linked": total_reclaimable_bytes,
            "total_reclaimable_gb_if_linked": reclaim_gb,
            "total_bytes_after_linking": total_unique_physical_bytes - total_reclaimable_bytes,
        },
        "total_reclaimable_gb_if_linked": reclaim_gb,
        "models": models_out,
        "unattached_companions": unattached_out,
        "duplicate_groups": duplicate_groups,
        "reference_plan": reference_plan,
        "rejected": rejected,
    }


def format_human_report(report: dict[str, Any]) -> str:
    """Format a plain-English, zero-jargon summary table."""
    lines: list[str] = []
    lines.append("Local AI Model Scan (Read-Only - nothing was changed)")
    lines.append("=" * 56)

    models = report["models"]
    if not models:
        lines.append("No ready-to-use AI model files were found in the checked folders.")
    else:
        rows: list[tuple[str, str, str, str, str]] = []
        for m in models:
            name = sanitize_text(m["display_name"], 36)
            src = SOURCE_LABELS.get(m["source"], m["source"])
            size = _format_bytes_human(m["total_size_bytes"])
            extras_parts: list[str] = []
            if m["is_split"]:
                extras_parts.append(f"{m['shard_count']} parts")
            comp_roles = {c["role"] for c in m["companions"]}
            if "projector" in comp_roles or "mmproj" in comp_roles:
                extras_parts.append("Vision add-on")
            if "adapter" in comp_roles:
                extras_parts.append("LoRA add-on")
            extras = ", ".join(extras_parts) if extras_parts else "-"
            if m["is_duplicate"]:
                if m["already_linked_to_canonical"]:
                    dup = f"Already shared ({m['duplicate_of_id']})"
                else:
                    dup = f"Same copy as {m['duplicate_of_id']}"
            else:
                dup = "Unique"
            rows.append((name, src, size, extras, dup))

        headers = ("Model", "Found in", "Size", "Extras", "Status")
        widths = [len(h) for h in headers]
        for row in rows:
            for i, col in enumerate(row):
                widths[i] = max(widths[i], len(col))

        fmt = "  ".join(f"{{:<{w}}}" for w in widths)
        lines.append(fmt.format(*headers))
        lines.append("  ".join("-" * w for w in widths))
        for row in rows:
            lines.append(fmt.format(*row))

    summary = report["summary"]
    lines.append("")
    lines.append(
        f"Models found: {summary['unique_model_count']} unique "
        f"({summary['total_model_entries']} total entries)"
    )
    lines.append(f"Actual space used on disk: {_format_bytes_human(summary['total_physical_unique_bytes'])}")
    lines.append(
        "Space you could save by linking duplicates: "
        f"{_format_bytes_human(summary['total_reclaimable_bytes_if_linked'])} "
        f"({report['total_reclaimable_gb_if_linked']:.6f} GB)"
    )

    if report["reference_plan"]:
        lines.append("")
        lines.append("Zero-copy shortcut plan (preview only - no links were created):")
        for plan in report["reference_plan"]:
            link_word = {
                "hardlink": "hardlink",
                "symlink": "symlink",
                "already_linked": "already shared",
            }.get(plan["suggested_link_type"], plan["suggested_link_type"])
            lines.append(
                f"  - {sanitize_text(plan['display_name'], 36)}: "
                f"[{link_word}] {sanitize_text(plan['ref_path'], 120)}"
            )

    if report["rejected"]:
        lines.append("")
        lines.append(f"Skipped files/items ({len(report['rejected'])}):")
        for item in report["rejected"]:
            code = sanitize_text(item["reason_code"], 40)
            detail = sanitize_text(item["detail"], 120)
            lines.append(f"  - [{code}] {sanitize_text(Path(item['path']).name, 60)}: {detail}")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only local GGUF model cache scanner for Ollama, LM Studio, "
            "and Hugging Face Hub caches. Never modifies files on disk."
        )
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        action="append",
        default=None,
        help="Explicit cache root folder(s) to scan (auto-detects tool layout). Disables default locations.",
    )
    parser.add_argument(
        "--ollama-root",
        action="append",
        default=[],
        help="Explicit Ollama models root directory (repeatable).",
    )
    parser.add_argument(
        "--lmstudio-root",
        action="append",
        default=[],
        help="Explicit LM Studio models root directory (repeatable).",
    )
    parser.add_argument(
        "--hf-root",
        action="append",
        default=[],
        help="Explicit Hugging Face Hub cache root directory (repeatable).",
    )
    parser.add_argument(
        "--ref-dir",
        default=None,
        help="Optional target folder for suggested read-only ref_path entries (never created or written to).",
    )
    parser.add_argument(
        "--hash-mode",
        choices=("auto", "full", "sampled"),
        default="auto",
        help="Fingerprinting mode: auto (full <=64 MB, sampled above), full, or sampled.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Emit JSON schema documentation to stdout and exit.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.schema:
        print(json.dumps(SCHEMA_DOC, indent=2))
        return 0

    configured_roots: list[tuple[str, Path]] = []
    explicit_supplied = bool(args.roots or args.ollama_root or args.lmstudio_root or args.hf_root)

    if args.roots:
        for group in args.roots:
            for raw in group:
                p = Path(os.path.expandvars(os.path.expanduser(raw)))
                src, effective_path = detect_root_source(p)
                configured_roots.append((src, effective_path))
    for raw in args.ollama_root:
        configured_roots.append(("ollama", Path(raw)))
    for raw in args.lmstudio_root:
        configured_roots.append(("lmstudio", Path(raw)))
    for raw in args.hf_root:
        configured_roots.append(("huggingface", Path(raw)))

    roots_to_scan = configured_roots if explicit_supplied else None
    ref_dir = Path(os.path.expandvars(os.path.expanduser(args.ref_dir))) if args.ref_dir else None

    report = scan_local_models(roots=roots_to_scan, ref_dir=ref_dir, hash_mode=args.hash_mode)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_human_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
