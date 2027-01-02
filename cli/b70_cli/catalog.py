"""Curated Tier-1 B70 model registry + automatic local GGUF discovery."""
from __future__ import annotations

import json
import mmap
import os
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import load_config
from . import gguf as _gguf
from .gguf import _SPLIT_SHARD_RE, _looks_like_lora_filename, is_auxiliary_gguf, read_gguf_meta, split_shard_total_bytes
from .hardware import PATH_SEPARATOR, WINDOWS, get_b70_home


GITHUB_REPO = "steveseguin/b70-optimization-lab"

B70_RUNTIME_RELEASE = {
    "tag": "arcane-v2.11-universal",
    "version": "v2.11-universal",
    "asset_name": "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz",
    "asset_url": (
        f"https://github.com/{GITHUB_REPO}/releases/download/"
        "arcane-v2.11-universal/arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz"
    ),
    "asset_sha256": "7a09d6b5e88dbb10cfc49fed444bd4627202cfabdecadf26ee904a25e4e2f3b7",
    "asset_bytes": 90333151,
    "manifest_url": (
        f"https://github.com/{GITHUB_REPO}/releases/download/"
        "arcane-v2.11-universal/manifest.json"
    ),
    "checksums_url": (
        f"https://github.com/{GITHUB_REPO}/releases/download/"
        "arcane-v2.11-universal/SHA256SUMS.txt"
    ),
}

# Only gate additions to the v1.6 dispatch (ac6d3d9e0e). Base Qwen3.5 MoE and
# external --draft already worked there. Never derive archive support from main.
ARCANE_GATED_ARCHS = frozenset({
    "deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer",
})
ARCANE_ARCHIVE_CAPS = {
    # Wave-21N (79754d2fbb), arcane/src/engine.hpp and tools/b70_engine.cpp.
    ("arcane-v2.1-universal", "3bf4c07baf10b30ed0c90b2454516db57a15fda74c5c7e892721da2660b38e0e"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "embedded-nextn"},
    # Wave-23B (847e6960d8), arcane-v2.3-universal.
    ("arcane-v2.3-universal", "0aaca0430a22f5570142ac0f191c47f72e5acb0b5cbb43eb069cf890c54ccc70"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "embedded-nextn"},
    # Wave-24S (ad86889396), arcane-v2.4-universal.
    ("arcane-v2.4-universal", "094e33995b318fa0f93e1020c7d6359d0f937bd92ef55a25c486a174d372d251"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-27E (30f809ca6b), arcane-v2.5-universal.
    ("arcane-v2.5-universal", "2b49a33c7145a021a89a16f7620e238e44fecc9b9a3ed6c65630cf4ddcc33c63"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-38 (b9cb55b998), arcane-v2.6-universal.
    ("arcane-v2.6-universal", "832bcbda7534aeea77d2e48688bd3759a70ae9b2e4a0a63792da591b5a972723"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-61 (3d21443bb1), arcane-v2.7-universal (adds Stage 4 native video: arcane_ltx25, arcane_minimax_h3).
    ("arcane-v2.7-universal", "c22044aeffe77c3d5530e26be6dd6cc9207c154cfde37a0f0f48f2b40ebe56e5"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-63 (f44724360a), arcane-v2.7.1-universal (fixes #731 tag provenance; adds W62 duet 1.83x + W63 --vae-bf16).
    ("arcane-v2.7.1-universal", "ceeb821949b75300dcfeba565f060bf3a6ff2848965b6907bde7592c37c567bd"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-70B (58e767c2cc), arcane-v2.8-universal (IKC Phase 0a/0b, LFM2.5 DSpark W66/W67, Muse W2AT-2AV, #737/#735/#732/#717/#712/#713).
    ("arcane-v2.8-universal", "fd3a4b03725afc93faa82e54b19001721b07e77a2837d71ac174d6601c01b244"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-74 (422d300be9), arcane-v2.9-universal (Studio P0-P3B, H1A/H1B, NC8/IKC1B, bundled serve modules, ikc-v0.9-internal, #761/#753/#768).
    ("arcane-v2.9-universal", "f35dd83ce9a90460a37bf7cb74609cf2d85235ebe665b84887813f8e5e37bf8c"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-75M4R (31d3740fdd), arcane-v2.10-universal (MiniCPM-o 5.5 full 4-tower omni + Canvas M-RoPE + 0-ULP duplex SNAP/REWIND, Wave-NC10, Muse O/X/AA).
    ("arcane-v2.10-universal", "d1c71ad0a0db77ddd4aa9979aa44559125b522e95beafb6ef2eeef2ba42e87c8"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
    # Wave-8D (5111ab3080), arcane-v2.11-universal (MiniCPM-o 5.5 Stage 5A-5F speech + Waves 1-7 vision/SHM/slice-cache/WS E2E, #804/#805/#810/#812-#816).
    ("arcane-v2.11-universal", "7a09d6b5e88dbb10cfc49fed444bd4627202cfabdecadf26ee904a25e4e2f3b7"):
        {"deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "deepseek41", "muse-glimmer", "embedded-nextn"},
}


# All native B70 models share the single unified zero-oneAPI B70 runtime release
INKLING2_RELEASE = B70_RUNTIME_RELEASE
B70_UNIVERSAL_MOE_ARCHS = frozenset({
    "qwen4exp", "qwen35moe", "gemma4", "deepseek2", "glm4moelite", "qwen3moe", "lfm2moe", "deepseek41",
})
# DeepSeek-V4.1-Flash runs expert-parallel over 1..8 B70s (six by default when available),
# one sequence, with a 16-bit KV cache in every mode (never --kv q8_0). Its
# speculative drafter is the DSpark block drafter GGUF (--draft dspark-*.gguf, --spec 1..5, default 5); the target
# model verifies every draft. Shards 1..5 hold the 153.9 GiB GPU backbone; shard 6 is the 125.9 GiB Q5_K Engram table
# (per_layer_token_embd), memory-mapped from NVMe rather than loaded into VRAM.
DEEPSEEK41_ARCH = "deepseek41"
DEEPSEEK41_EP_CARDS = 6  # Legacy topology and automatic selection ceiling.
DEEPSEEK41_MIN_CARDS = 1
DEEPSEEK41_MAX_CARDS = 8
DSPARK_SPEC_MAX = 5
DSPARK_SPEC_DEFAULT = 5
# Wave-16C: LFM2.5 dense (lfm2) and MoE (lfm2moe) run on the native LFM3 graph: one card, one slot.
B70_UNIVERSAL_LFM_ARCHS = frozenset({"lfm3", "lfm2", "lfm2moe"})
B70_UNIVERSAL_ARCHS = B70_UNIVERSAL_MOE_ARCHS | B70_UNIVERSAL_LFM_ARCHS | {
    "llama", "qwen2", "qwen3", "phi3", "qwen35", "minicpm5", "muse-glimmer",
}
B70_UNIVERSAL_TP_ARCHS = frozenset({
    "muse-glimmer",
    "llama", "qwen2", "qwen3", "phi3", "qwen35", "qwen4exp", "qwen35moe", "deepseek2", "glm4moelite", "minicpm5",
    # Wave-13B: b70_engine runs Gemma-4 tensor parallel on 2 or 4 cards (one sequence, slots=1).
    "gemma4",
})
B70_UNIVERSAL_RELEASE = B70_RUNTIME_RELEASE

# --gpu-target choices accepted by arcane/scripts/make-release.sh. "bmg_g21" covers BMG-G21
# SKUs (B60/B50/B580/B570 -> build_target intel_gpu_bmg_g21); "xe2_fat" embeds both BMG-G31 and
# BMG-G21 AOT images; default remains "bmg_g31" for B70 releases.
MAKE_RELEASE_GPU_TARGETS = ("bmg_g31", "bmg_g21", "xe2_fat", "spir64")

# Wave-16D: Qwen3.5-family GGUFs (dense qwen35, MoE qwen35moe) carrying their own nextn MTP block (e.g. Ornith-1.5's
# blk.40) self-speculate with no --draft file. Wave-16C measured Ornith-1.5-35B-A3B Q4_K_M at depth 2: 161.42 tok/s 1x
# and 210.68 tok/s 4x, lossless (FP16 KV, 256/256 bit-exact vs plain decode), +21-28%. The CLI defaults to this depth
# on one-sequence launches; an explicit --mtp N (including 0), --draft or --no-drafter always wins.
QWEN35_EMBEDDED_MTP_ARCHS = frozenset({"qwen35", "qwen35moe"})
QWEN35_EMBEDDED_MTP_DEFAULT = 2


def _deepseek41_engine_supports(engine_bin: Path, *refusals: bytes, required: bytes | None = None,
                               allow_standin: bool = True) -> bool:
    """Older probes accept missing or empty stand-ins. New offload options require a real marker."""
    try:
        if engine_bin.stat().st_size == 0:
            return allow_standin
        with open(engine_bin, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as image:
            if required is not None and image.find(required) < 0:
                return False
            return all(image.find(marker) < 0 for marker in refusals)
    except FileNotFoundError:
        return allow_standin
    except (OSError, ValueError):
        return False


def _deepseek41_engine_supports_multi_ep(engine_bin: Path) -> bool:
    return _deepseek41_engine_supports(engine_bin, b"ERROR: deepseek41 needs exactly six GPUs")


def _deepseek41_engine_supports_offload_flags(engine_bin: Path) -> bool:
    return _deepseek41_engine_supports(engine_bin, required=b"--moe-host-gb", allow_standin=False)


def _gguf_tensor_info(path: Path) -> Iterator[tuple[bytes, int]]:
    """Yield names and GGML types from the tensor table without reading weight data."""
    with path.open("rb") as fh:
        if _gguf._read_exact(fh, 4) != _gguf.GGUF_MAGIC:
            return
        _version, tensor_count, kv_count = struct.unpack("<IQQ", _gguf._read_exact(fh, 20))
        for _ in range(kv_count):
            _gguf._read_str(fh)
            (vtype,) = struct.unpack("<I", _gguf._read_exact(fh, 4))
            _gguf._skip_value(fh, vtype)
        for _ in range(tensor_count):
            tname = _gguf._read_str(fh)
            (n_dims,) = struct.unpack("<I", _gguf._read_exact(fh, 4))
            fh.seek(8 * n_dims, 1)
            ggml_type, _offset = struct.unpack("<IQ", _gguf._read_exact(fh, 12))
            yield tname, ggml_type


def gguf_prism_quants(path: Path) -> set[str]:
    """Prism uses custom tensor types even in mixed GGUFs with a standard general.file_type."""
    # arcane/include/loaders/gguf.hpp
    prism = {142: "PQ2_0", 143: "PTQ1_0"}
    return {prism[t] for _, t in _gguf_tensor_info(path) if t in prism}


def embedded_mtp_layers(entry: "ModelEntry") -> int:
    """Number of nextn MTP layers embedded in a local Qwen3.5-family GGUF (0 when none or unreadable).

    Mirrors arcane/include/loaders/gguf.hpp: ``<arch>.nextn_predict_layers`` when present; otherwise a file whose last
    block holds ``nextn.eh_proj.weight`` and no ``attn_norm.weight`` (41-block Ornith files without the key) has one."""
    arch = (entry.architecture or "").lower()
    if arch not in QWEN35_EMBEDDED_MTP_ARCHS or not entry.local_path:
        return 0
    path = Path(entry.local_path)
    if not path.is_file() or path.suffix.lower() != ".gguf":
        return 0
    try:
        meta = read_gguf_meta(path)
        layers = int(meta.get("nextn_predict_layers") or 0)
        if layers > 0:
            return layers
        n_blocks = int(meta.get("block_count") or 0)
        if n_blocks > 1:
            last = f"blk.{n_blocks - 1}.".encode()
            names = {name for name, _ in _gguf_tensor_info(path) if name.startswith(last)}
            if last + b"nextn.eh_proj.weight" in names and last + b"attn_norm.weight" not in names:
                return 1
    except (OSError, ValueError, KeyError, struct.error):
        return 0
    return 0


def is_native_universal_meta(meta: dict[str, Any]) -> bool:
    """Source routing only. The selected runtime is checked separately before pull/launch."""
    arch = (meta.get("architecture") or "").lower()
    if int(meta.get("expert_count") or 0) > 0:
        return arch in B70_UNIVERSAL_MOE_ARCHS
    return arch in B70_UNIVERSAL_ARCHS


@dataclass
class ModelFileSpec:
    filename: str
    hf_repo: str
    revision: str = "main"
    bytes_size: int = 0
    sha256: str = ""
    role: str = "main"  # main | metadata | dflash | drafter | drafter_alt | lora | vision | audio | tts | token2wav | shard | engram
    hf_subdir: str = ""
    local_filenames: tuple[str, ...] = ()
    supported: bool = True  # False lists a future companion without pulling it.
    default_scale: float = 1.0  # Used when role == "lora".

    @property
    def is_embedding(self) -> bool:
        # The original Qwen4 two-part manifest predates the separate Engram role.
        return self.role == "engram" or (
            self.role == "shard" and self.filename.startswith("Qwen4-")
            and self.filename.endswith("-00002-of-00002.gguf")
        )


@dataclass
class ModelEntry:
    id: str
    name: str
    tier: int  # 1 = hand-optimized B70 custom engine, 2 = universal fallback (llama-server)
    engine: str  # inkling2 | llama-server
    architecture: str
    aliases: list[str] = field(default_factory=list)
    summary: str = ""
    verified_tps: str = ""
    min_b70_cards: int = 1
    hf_repo: str = ""
    files: list[ModelFileSpec] = field(default_factory=list)
    local_path: str | None = None
    drafter_path: str | None = None
    vision_path: str | None = None
    lora_path: str | None = None
    ple_path: str | None = None
    size_bytes: int = 0
    release: dict[str, Any] | None = None
    modality: str = "text"


# DFlash-2 checkpoints are selectable companions, never standalone catalog targets.
QWEN4_DFLASH2_DRAFTERS = {
    "dblaze": {
        "aliases": ("dblaze-ft",),
        "hf_repo": "nxtlvltech/DBlaze-FT-Qwen4-35B-A3B",
        "revision": "e51eddfdceab82247fa024e14487ce8f47d159cf",
        "dir_name": "DBlaze-FT-Qwen4-35B-A3B",
        "files": [("config.json", 2109), ("model.safetensors", 790326352)],
    },
    "dblaze-v4": {
        "aliases": ("dblaze_v4",),
        "hf_repo": "nxtlvltech/Qwen4-35B-A3B-B-Line-DBlaze-V4",
        "revision": "99772ed0c7b45cf7c1a4cced3c1a8891c884301b",
        "dir_name": "DBlaze-V4-Qwen4-35B-A3B",
        "files": [("config.json", 2098), ("model.safetensors", 790326352)],
        "sha256s": {
            "config.json": "732f6d6f74fe7f54111ba252cff614e247fb1ce1728944e28e5f0129578337ba",
            "model.safetensors": "9cc406cf084482652d47f2f8a0792ca88e41f44a1c88fd7e1af98bbd2965240c",
        },
    },
    "radixark": {
        "aliases": ("dflash2",),
        "hf_repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "revision": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
        "dir_name": "Qwen4-35B-A3B-Dflash2",
        "files": [("config.json", 2072), ("model.safetensors", 790326352)],
    },
}


def qwen4_dflash_key(raw: str | None, *, allow_cwd_path: bool = True) -> str | None:
    """An existing path takes precedence over a short drafter name when allow_cwd_path is True."""
    if isinstance(raw, str):
        stripped = raw.strip()
        key = stripped.lower()
        for name, spec in QWEN4_DFLASH2_DRAFTERS.items():
            if key in (name, *spec["aliases"]) and (
                not allow_cwd_path or not Path(stripped).expanduser().exists()
            ):
                return name
    return None


def _native_entry(model_id: str, name: str, arch: str, aliases: list[str], files: list[ModelFileSpec],
                  summary: str = "") -> ModelEntry:
    return ModelEntry(
        id=model_id, name=name, architecture=arch, aliases=aliases, summary=summary,
        tier=1, engine="b70-universal", release=B70_RUNTIME_RELEASE,
        hf_repo=files[0].hf_repo, files=files,
        size_bytes=sum(f.bytes_size for f in files if f.role in ("main", "metadata", "shard", "engram")),
    )


_DSV41_Q8_PREFIX = (5782086, 50536121984, 50536121984, 50536122016, 50536122016, 50536122016, 36097230048)


def _unsloth_dsv41_1214_entry(quant: str, aliases: list[str], sizes: tuple[int, ...],
                              placement: str = "", *, verified_tps: str = "", sha256s: tuple[str, ...] = ()) -> ModelEntry:
    if sha256s and len(sha256s) != len(sizes):
        raise ValueError("Expected one SHA-256 per DeepSeek shard")
    repo = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
    rev = "d84dcdef7b153330554f89c54070152486b12b8f"
    base = "DeepSeek-V4.1-Flash-1214"
    # Nine-part releases keep a backbone shard AFTER the Engram table.
    engram = 8 if len(sizes) == 9 else len(sizes)
    files = []
    for i, size in enumerate(sizes, 1):
        if i == engram and quant == "BF16":
            files.append(ModelFileSpec(
                f"{base}-engram-MXFP8.gguf_file", repo, rev, size,
                sha256="74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80",
                role="engram", hf_subdir="engram",
            ))
        else:
            role = "main" if i == 1 else "engram" if i == engram else "shard"
            files.append(ModelFileSpec(f"{base}-{quant}-{i:05d}-of-{len(sizes):05d}.gguf",
                                       repo, rev, size, sha256=sha256s[i - 1] if sha256s else "",
                                       role=role, hf_subdir=quant))
    files.append(ModelFileSpec(
        f"dspark-{base}-Q8_0.gguf", repo, rev, 7976914912,
        sha256="adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887", role="drafter",
    ))
    entry = _native_entry(
        f"{base}-{quant}".lower().replace("_", "-"), f"{base} ({quant} + DSpark)",
        DEEPSEEK41_ARCH, aliases, files,
        f"{quant} with NVMe-mapped Engram, FP16 KV and a Q8_0 DSpark drafter. {placement}".strip(),
    )
    entry.min_b70_cards = DEEPSEEK41_MIN_CARDS
    entry.verified_tps = verified_tps
    return entry


def _qwen4_variants() -> list[ModelEntry]:
    unsloth = "unsloth/Qwen4-35B-A3B-GGUF"
    revision = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
    xe = "SergiioB/Qwen4-35B-A3B-XeBit4"
    xe_rev = "f44c78a9f754dbbc2dc7d3dc88e6c47fc1a01918"
    gsq = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
    gsq_rev = "38e9fe264223145a2c0b52e77d569da0a1161e9f"
    return [
        _native_entry(
            "qwen4-35b-a3b-xebit4", "Qwen4-35B-A3B (XeBit4)", "qwen4exp",
            ["qwen4-xebit4", "qwen4-35b-xebit4"],
            [
                ModelFileSpec("config.json", xe, xe_rev, 4760),
                *[ModelFileSpec(filename, xe, xe_rev, size, role="metadata") for filename, size in (
                    ("tokenizer.json", 13305274), ("tokenizer_config.json", 7334),
                    ("chat_template.jinja", 11897), ("generation_config.json", 201),
                    ("model.safetensors.index.json", 164234), ("tensor_sha256_manifest.json", 412124),
                )],
                *[ModelFileSpec(f"model-{i:05d}.safetensors", xe, xe_rev, size, role="shard")
                  for i, size in enumerate((4080059384, 4198722808, 3949173080, 4196986728, 4198240240, 938754904), 1)],
                ModelFileSpec("ngram_int8_row128.bin", xe, xe_rev, 20800470016, role="engram"),
                ModelFileSpec("mmproj-BF16.gguf", unsloth, revision, 902822144, role="vision"),
            ],
            "XeBit4 safetensors with streamed n-gram embeddings. Default DFlash-2 drafter is DBlaze-FT.",
        ),
        _native_entry(
            "qwen4-35b-a3b-gsq-rco-iq3-s", "Qwen4-35B-A3B (GSQ-RCO-IQ3_S)", "qwen4exp",
            ["qwen4-iq3s", "qwen4-gsq-rco-iq3s", "qwen4-35b-iq3s"],
            [
                ModelFileSpec("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", gsq, gsq_rev, 16613949728),
                ModelFileSpec("Qwen4-35B-A3B-ngram-BF16.gguf", gsq, gsq_rev, 40960917696,
                              role="engram", hf_subdir="ngram"),
                ModelFileSpec("mmproj-Qwen4-35B-A3B-BF16.gguf", gsq, gsq_rev, 902822048, role="vision"),
            ],
            "GSQ-RCO-IQ3_S GGUF with a separate BF16 n-gram table.",
        ),
        _native_entry(
            "qwen4-35b-a3b-bf16", "Qwen4-35B-A3B (BF16)", "qwen4exp",
            ["qwen4-bf16", "qwen4-35b-bf16", "qwen4-full-bf16"],
            [
                *[ModelFileSpec(f"Qwen4-35B-A3B-BF16-{i:05d}-of-00003.gguf", unsloth, revision, size,
                                role=role, hf_subdir="BF16")
                  for i, (size, role) in enumerate(((36113704416, "main"), (35736365888, "shard"),
                                                   (40960917696, "engram")), 1)],
                ModelFileSpec("mmproj-BF16.gguf", unsloth, revision, 902822144, role="vision"),
            ],
            "Three-part BF16 GGUF with streamed n-gram embeddings.",
        ),
    ]


def _qwen38_files(quant: str, size: int) -> list[ModelFileSpec]:
    repo = "unsloth/Qwen3.8-27B-GGUF"
    rev = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
    local = ("Qwen3.8-27B-Q4_K_M.gguf",) if quant == "UD-Q4_K_M" else ()
    return [
        ModelFileSpec(f"Qwen3.8-27B-{quant}.gguf", repo, rev, size, local_filenames=local),
        ModelFileSpec("mtp-Qwen3.8-27B-Q4_0.gguf", repo, rev, 1369590656, role="drafter", hf_subdir="MTP"),
        ModelFileSpec("mmproj-BF16.gguf", repo, rev, 931146432, role="vision"),
    ]


def _gemma_e4b_entry(quant: str, size: int, aliases: list[str]) -> ModelEntry:
    repo = "unsloth/gemma-4-E4B-it-GGUF"
    rev = "bfc15c382204943c3a8fff0c750b94ae2364d7a3"
    q8 = quant == "UD-Q8_K_XL"
    entry = _native_entry(
        "gemma-4-e4b" if q8 else "gemma-4-e4b-q4km", f"Gemma 4 E4B-it ({quant})", "gemma4", aliases,
        [
            ModelFileSpec(f"gemma-4-E4B-it-{quant}.gguf", repo, rev, size,
                          local_filenames=("gemma-4-E4B-it-Q8_0.gguf",) if q8 else ()),
            ModelFileSpec("mtp-gemma-4-E4B-it-Q8_0.gguf", repo, rev, 98653248, role="drafter", hf_subdir="MTP"),
            ModelFileSpec("mmproj-BF16.gguf", repo, rev, 991552320, role="vision"),
        ],
        "Gemma 4 E4B with vision and audio support, optional BF16 projector and Q8_0 MTP drafter.",
    )
    entry.verified_tps = "Verified live on Win11 1x B70 and Intel Xe1 HTTP smoke (promoted from untested; consolidated tok/s sweep pending)"
    return entry


def _minicpmo55_entry() -> ModelEntry:
    repo = "openbmb/MiniCPM-o-5_5-gguf"
    rev = "002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b"
    files = [
        ModelFileSpec("MiniCPM-o-5_5-Q4_K_M.gguf", repo, rev, 21166323776,
                      sha256="20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b", role="main"),
        ModelFileSpec("MiniCPM-o-5_5-vision-F16.gguf", repo, rev, 1106898496,
                      sha256="f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b",
                      role="vision", hf_subdir="vision"),
        ModelFileSpec("MiniCPM-o-5_5-audio-F16.gguf", repo, rev, 630791392,
                      sha256="b7e0f0c105a0acfd4da33c858c50e69a2bb57f68f81d8fdf89f26cd386f45cef",
                      role="audio", hf_subdir="audio"),
        ModelFileSpec("MiniCPM-o-5_5-tts-F16.gguf", repo, rev, 837197888,
                      sha256="124ecc2d496e5cd44a694bb47db9fbc2247d73be987e77ce979591f9be03f521",
                      role="tts", hf_subdir="tts"),
        ModelFileSpec("MiniCPM-o-5_5-projector-F16.gguf", repo, rev, 4331808,
                      sha256="3e60e7ecb957016c24c502f23358af95127116e6010445439ef063176f7353fd",
                      role="tts", hf_subdir="tts"),
        ModelFileSpec("encoder.gguf", repo, rev, 151338848,
                      sha256="b8184d7a78d5bc40ae88aee946fdec898f4dd07f10fc966258dc951dc5db93b8",
                      role="token2wav", hf_subdir="token2wav-gguf"),
        ModelFileSpec("flow_matching.gguf", repo, rev, 458250144,
                      sha256="f8d710a1bd986f2a4e8e826df42580f10b7f700150a653c4f6534d0bb8b00ad7",
                      role="token2wav", hf_subdir="token2wav-gguf"),
        ModelFileSpec("flow_extra.gguf", repo, rev, 13663232,
                      sha256="df73ff4e43f7b1f96b8ffcf546c5d0fc49fa177c3d9f6d5c4b9acfe9e61c4905",
                      role="token2wav", hf_subdir="token2wav-gguf"),
        ModelFileSpec("causal_hift.gguf", repo, rev, 83079104,
                      sha256="9bbba4ea8d102c6c31d20d889c054c3845eb99c5180959acd8b5f234a8415a73",
                      role="token2wav", hf_subdir="token2wav-gguf"),
        ModelFileSpec("prompt_cache.gguf", repo, rev, 211612928,
                      sha256="419aeed1da6d65e37453b93e3f71637176ac3fc04900f59151b8dd0aa6ed3486",
                      role="token2wav", hf_subdir="token2wav-gguf"),
    ]
    entry = _native_entry(
        "minicpm-o-5.5",
        "MiniCPM-o 5.5 (Q4_K_M + Omni)",
        "qwen35moe",
        ["minicpm-o", "minicpmo", "minicpmo55", "minicpm-o-5.5-q4km"],
        files,
        summary=(
            "Official Apache-2.0 4-tower omni stack on 1x Arc Pro B70: Qwen3.5-MoE Thinker + SigLIP/minicpmo5 Vision "
            "+ Whisper-medium Audio + Llama-768 TTS + token2wav Conformer/DiT/HiFT vocoder + Canvas M-RoPE + 0-ULP "
            "duplex SNAP/REWIND. All 10 GGUFs (22.97 GiB) fit simultaneously (23.86 GiB @ 8K, 26.20 GiB @ 131K). "
            "Deeply tuned for live 1080p vision, speech & audio (--omni; native audio/speech/duplex via bin/arcane)."
        ),
    )
    entry.min_b70_cards = 1
    entry.modality = "omni"
    entry.verified_tps = (
        "1x B70 (Q4_K_M + omni, 16-bit KV): 5.12 FPS Balanced / 2.72 FPS Lossless fresh full-detail 1080p E2E; "
        "Stage 3C text (no draft): 129.3-141.2 Lossless / 135.7-141.4 Balanced tok/s (mean 135.2 / 137.6); "
        "8K prefill 2,893.7 Lossless / 3,815.9 Balanced tok/s; all 10 omni GGUFs fit 23.86 GiB @ 8K / 26.20 GiB @ 131K"
    )
    return entry


def _ajax9b_entries() -> list[ModelEntry]:
    repo = "pewdsiepie/Ajax-9B-GGUF"
    rev = "9b5d7f1e836ebf8c3d1061264aedfb482ced73ed"

    def _files(quant_filename: str, main_bytes: int, main_sha: str) -> list[ModelFileSpec]:
        return [
            ModelFileSpec(quant_filename, repo, rev, main_bytes, sha256=main_sha, role="main"),
            ModelFileSpec(
                "ajax-adapter-f32.gguf", repo, rev, 346260896,
                sha256="9829109f27c7cd01a9ab11e3e9a1a4d8ed1b000d776d373aad05aec43428184f",
                role="lora", default_scale=1.0,
            ),
            ModelFileSpec(
                "mmproj-ajax-f16.gguf", repo, rev, 918165440,
                sha256="c8cdf77cfff9640da21570a7cd9a520eba6385d38f4fd825a3b1a9c6dde16ec9",
                role="vision",
            ),
        ]

    q4 = _native_entry(
        "ajax-9b",
        "Ajax-9B (Q4_K_M + LoRA)",
        "qwen35",
        ["pewdiepie", "pewdsiepie", "ajax"],
        _files(
            "ajax-base-Q4_K_M.gguf", 5780098720,
            "0484bdb9ce47c5ffc3f2bdee86c1a7a6a91ae3b31a1563baf73d707160b63723",
        ),
        summary=(
            "Ajax-9B Q4_K_M (Qwen3.5-9B base) on single-card b70-universal with lossless FP16 KV default "
            "and required F32 LoRA adapter (auto-pulled and auto-attached as --lora ajax-adapter-f32.gguf:1.0; "
            "pass --no-lora for the unadapted base). Optional F16 vision mmproj via --vision. "
            "Trained upstream for Odysseus tool schemas. SHA-256s verified via HF LFS + SHA256SUMS."
        ),
    )
    q4.verified_tps = (
        "Live 1x B70 (Q4_K_M, ChatML, lossless FP16 KV): 84.08 tok/s base | "
        "84.46 tok/s --lora :0.0 (64/64 bit-exact) | 61.17 tok/s --lora :1.0"
    )
    q8 = _native_entry(
        "ajax-9b-q8",
        "Ajax-9B (Q8_0 + LoRA)",
        "qwen35",
        ["ajax-q8", "ajax-9b-q8-0"],
        _files(
            "ajax-base-Q8_0.gguf", 9786068640,
            "b3fea3baa3442cb3480754d34107311e7f7649445f8628d25a8ea4db319bafe9",
        ),
        summary=(
            "Ajax-9B Q8_0 (Qwen3.5-9B base) on single-card b70-universal with lossless FP16 KV default "
            "and required F32 LoRA adapter (auto-pulled and auto-attached as --lora ajax-adapter-f32.gguf:1.0; "
            "pass --no-lora for the unadapted base). Optional F16 vision mmproj via --vision. "
            "Trained upstream for Odysseus tool schemas. SHA-256s verified via HF LFS + SHA256SUMS."
        ),
    )
    return [q4, q8]


def _agent_venus_entries() -> list[ModelEntry]:
    repo = "netprojects/Agent-Venus-35BA3B-GGUF"
    rev = "7288739da16fdf3704f75194a76f53bc1e3b1c7c"
    mmproj = ModelFileSpec(
        "mmproj-Agent-Venus-35BA3B-BF16.gguf", repo, rev, 902822592,
        sha256="7b55a9bf58096182e6c3bf2dc0a203895fed306e48657c67e492c67eba086742",
        role="vision",
    )
    specs = (
        (
            "agent-venus-35ba3b-q4-k-m", "Agent-Venus-35BA3B (Q4_K_M)",
            ["agent-venus", "agent-venus-35ba3b", "venus", "venus-35b", "agent-venus-q4km"],
            "Agent-Venus-35BA3B-Q4_K_M.gguf", 35184587584,
            "874cf2eb5d62506f8e6233d2efe3e75aed4f3a9a8c1f15cffe31d85cdc26191e",
            "Win11 1x B70 (Q4_K_M, lossless, host-mapped PLE): 165.6 tok/s | 2,837 PF | 271.5 wide-4 | 20 ms vision",
        ),
        (
            "agent-venus-35ba3b-q4-k-xl", "Agent-Venus-35BA3B (Q4_K_XL)",
            ["agent-venus-q4kxl", "venus-q4kxl"],
            "Agent-Venus-35BA3B-Q4_K_XL.gguf", 38799422272,
            "6e402ff33e053c70b787d3d05693a04eb8e57c6b8d11937ebcbbb4cadefad649",
            "",
        ),
        (
            "agent-venus-35ba3b-q5-k-xl", "Agent-Venus-35BA3B (Q5_K_XL)",
            ["agent-venus-q5kxl", "venus-q5kxl"],
            "Agent-Venus-35BA3B-Q5_K_XL.gguf", 41918952768,
            "70a1accf5b3f47493371362f30adf575d986dcdfccef5967c04b38529075e2e2",
            "",
        ),
        (
            "agent-venus-35ba3b-q6-k-xl", "Agent-Venus-35BA3B (Q6_K_XL)",
            ["agent-venus-q6kxl", "venus-q6kxl"],
            "Agent-Venus-35BA3B-Q6_K_XL.gguf", 44531315520,
            "e14ed2bf63f49eb6e51d553bf0dafa476442091a71518aefe64974a721596a42",
            "",
        ),
        (
            "agent-venus-35ba3b-q8-0", "Agent-Venus-35BA3B (Q8_0)",
            ["agent-venus-q8", "venus-q8"],
            "Agent-Venus-35BA3B-Q8_0.gguf", 59993232192,
            "4e23def09bff94e695bd7d6b34e91086ec889d9b7b3b529aa3e2714bd739c78a",
            "",
        ),
    )
    entries: list[ModelEntry] = []
    for model_id, name, aliases, filename, size, sha, tps in specs:
        entry = _native_entry(
            model_id, name, "qwen4exp", aliases,
            [ModelFileSpec(filename, repo, rev, size, sha256=sha, role="main"), mmproj],
            summary=(
                "inclusionAI Agent-Venus-35BA3B (qwen4exp) on native b70-universal with host-mapped "
                "per_layer_token_embd and optional BF16 vision mmproj via --vision. "
                "SHA-256 pinned from HF API LFS oid.sha256 only (upstream repo publishes no SHA256SUMS)."
            ),
        )
        entry.verified_tps = tps
        entries.append(entry)
    return entries


def _agnes_31_flash_entries() -> list[ModelEntry]:
    repo = "Preyazz/Agnes-3.1-Flash-GGUF"
    rev = "8346791a749fdf9c5fc7b2cf7b7f92a0b287c981"
    mmproj = ModelFileSpec(
        "mmproj-Agnes-3.1-Flash-BF16.gguf", repo, rev, 902822272,
        sha256="166d38a51e8d3d1814a183eac8156010f770f675dd1294c9f3669b54b7775c85",
        role="vision",
    )
    specs = (
        (
            "agnes-3.1-flash-iq2-s", "Agnes-3.1-Flash (IQ2_S)",
            ["agnes", "agnes-3.1-flash", "agnes-3.1", "agnes-iq2s", "agnes-3.1-flash-iq2s"],
            "Agnes-3.1-Flash-IQ2_S.gguf", 26673311072,
            "5f9541735b44a1befd7c1b0428eb730f9ee2f09289339ba9348e5db9e6bbcf7d",
            "1x B70 (IQ2_S, lossless, mtp=2): 150.97 tok/s | 319.9 tok/s prefill | 79.2% spec acceptance (2.58 tok/step)",
        ),
        (
            "agnes-3.1-flash-iq4-xs", "Agnes-3.1-Flash (IQ4_XS)",
            ["agnes-iq4xs", "agnes-3.1-flash-iq4xs"],
            "Agnes-3.1-Flash-IQ4_XS.gguf", 35778882912,
            "e04507eab31b829b876e29d408af94ad76295edbf31cb4f303adc8ad1324e23e",
            "",
        ),
        (
            "agnes-3.1-flash-q4-k-m", "Agnes-3.1-Flash (Q4_K_M)",
            ["agnes-q4km", "agnes-3.1-flash-q4km"],
            "Agnes-3.1-Flash-Q4_K_M.gguf", 38742420832,
            "061654ce221a73874615d5ede66f7c393c60d05d060743d656fd8f16dec060ed",
            "",
        ),
        (
            "agnes-3.1-flash-q8-0", "Agnes-3.1-Flash (Q8_0)",
            ["agnes-q8", "agnes-3.1-flash-q8"],
            "Agnes-3.1-Flash-Q8_0.gguf", 67233033344,
            "ee6488670adb02d682181398a62e8f6eb3728f4c007466b6c21aead1b2c9cd4e",
            "",
        ),
    )
    entries: list[ModelEntry] = []
    for model_id, name, aliases, filename, size, sha, tps in specs:
        entry = _native_entry(
            model_id, name, "qwen4exp", aliases,
            [ModelFileSpec(filename, repo, rev, size, sha256=sha, role="main"), mmproj],
            summary=(
                "Agnes-AI Agnes-3.1-Flash (qwen4exp) on native b70-universal with per_layer_token_embd "
                "bundled inline in each quant GGUF and optional BF16 vision mmproj via --vision. "
                "SHA-256s verified via HF LFS + SHA256SUMS.txt."
            ),
        )
        entry.verified_tps = tps
        entries.append(entry)
    return entries


def built_in_catalog() -> list[ModelEntry]:
    """Pinned Tier-1 optimized models + curated B70-tested models."""
    bonsai = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"
    bonsai_rev = "28a7093cc25bc151cc2b284c5570f12ce343fdcf"
    minicpm = "openbmb/MiniCPM5-2B-GGUF"
    minicpm_rev = "8ad02b786ab81e33d465e1c80562640c55ab2877"
    lfm3 = "LiquidAI/LFM3-1.7B-GGUF"
    lfm3_rev = "cd0c74c575b5c416f3011b5b4c298077f26ca8c2"
    muse = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    muse_rev = "916bf4e6737f6e99751310a7d4c569f21da516aa"
    return [
        ModelEntry(
            id="inkling-2-mini",
            name="Inkling-2-Mini (UD-IQ4_XS + DFlash2)",
            tier=1,
            engine="inkling2",
            architecture="inkling2_loop",
            aliases=["inkling", "inkling2", "inkling-2-mini-iq4xs-ownrt-b70"],
            summary="Flagship custom Xe2 SYCL/ESIMD/XMX runtime (zero-oneAPI bundle, NVFP4 ESIMD DPAS). Lossless FP16 KV by default; balanced/speed presets opt-in when the engine declares them. DFlash-2 drafter, direct-worker mmproj vision, inkling2 tool calls. 1x/2x/4x B70 + c=32 wide.",
            verified_tps="v2.0 sweep (gen 256, ctx 8K, 3-prompt mean; Balanced is lossy): 162.8 lossless / 178.7 balanced tok/s (1x) | 213.4 / 237.1 (2x TP=2) | 252.7 / 271.6 (4x TP=4) | Wave-18K lab (4x): 393+ lossless tok/s",
            min_b70_cards=1,
            hf_repo="unsloth/Inkling-2-Mini-GGUF",
            files=[
                ModelFileSpec(
                    filename="Inkling-2-Mini-UD-IQ4_XS.gguf",
                    hf_repo="unsloth/Inkling-2-Mini-GGUF",
                    revision="45fd08764f2b0bf16b03a5483a80e5c7aaec8772",
                    bytes_size=15733755232,
                    sha256="a861d21e7c6d7bc69d8cdcdfb9eb195fd37ef1cd2ab31499db61cd7d30d9b3a1",
                    role="main",
                ),
                ModelFileSpec(
                    filename="dflash2-Inkling-2-Mini-Q8_0.gguf",
                    hf_repo="unsloth/Inkling-2-Mini-GGUF",
                    revision="main",
                    bytes_size=0,
                    sha256="",
                    role="drafter",
                ),
                ModelFileSpec(
                    filename="dspark-Inkling-2-Mini-Q8_0.gguf",
                    hf_repo="unsloth/Inkling-2-Mini-GGUF",
                    revision="45fd08764f2b0bf16b03a5483a80e5c7aaec8772",
                    bytes_size=402278560,
                    sha256="2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773",
                    role="drafter_alt",
                ),
                ModelFileSpec(
                    filename="mmproj-BF16.gguf",
                    hf_repo="unsloth/Inkling-2-Mini-GGUF",
                    revision="45fd08764f2b0bf16b03a5483a80e5c7aaec8772",
                    bytes_size=641805760,
                    sha256="2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7",
                    role="vision",
                ),
            ],
            size_bytes=15733755232,
            release=INKLING2_RELEASE,
        ),
        _native_entry(
            "muse-glimmer-1.5-30b", "Muse Glimmer 1.5 30B (INT4-Q4_K)", "muse-glimmer",
            ["muse15", "muse-glimmer", "muse-glimmer-1.5", "muse-glimmer-1.5-30b-int4-q4-k"],
            [
                ModelFileSpec("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", muse, muse_rev, 15686273440,
                              sha256="ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
                ModelFileSpec("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", muse, muse_rev, 1883980192,
                              sha256="f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
                              role="drafter"),
                ModelFileSpec("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", muse, muse_rev, 1664293760,
                              sha256="7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827",
                              role="vision"),
            ],
            "Packaged in arcane-v2.4-universal (1, 2 or 4 B70s, FP16 KV, Megatron row-parallel TP in Balanced/Speed). "
            "Pass --vision mmproj-Muse-Glimmer-1.5-30B-INT4.gguf for native image input, --draft for 16-row DFlash-2/DDTree, "
            "and --tool-dialect muse_atem (auto-detected) for native ATEM tool calling. "
            "Waves 24P–24R (code/math/prose/tool mean, ctx=8K): 1x 64.0 / 96.6 / 137.3 tok/s | "
            "2x 100.3 / 156.4 / 212.5 | 4x 129.3 / 200.0 / 254.5 (math 351.1, P2048 1,515.2 tok/s).",
        ),
        ModelEntry(
            id="gemma-4-26b-a4b",
            name="Gemma 4 26B-A4B-it (UD-Q8_K_XL)",
            tier=1,
            engine="b70-universal",
            architecture="gemma4",
            aliases=["gemma4", "gemma4-26b", "gemma4-26b-a4b-q8-b70"],
            summary="Native Xe2 Arcane runtime (128-expert MoE, Grouped MoE XMX DPAS prefill, 0-ULP ESIMD MoE decode, FP16 & Q8_0 KV). Pass the official gemma4-assistant MTP drafter with --draft (e.g. mtp-gemma-4-26B-A4B-Q4_0.gguf); gemma4 tool calls.",
            verified_tps="v2.0 sweep (gen 256, ctx 8K, 3-prompt mean; Balanced is lossy), MTP drafter: 122.4 lossless / 122.1 balanced tok/s (1x) | 150.3 / 144.3 (2x TP=2) | 62.2-68.3 tok/s (1x plain, 32/32 exact)",
            min_b70_cards=1,
            hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
            files=[
                ModelFileSpec(
                    filename="gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf",
                    hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
                    role="main",
                )
            ],
            release=B70_RUNTIME_RELEASE,
        ),
        ModelEntry(
            id="qwen4-35b-a3b",
            name="Qwen4-35B-A3B (UD-Q4_K_XL)",
            tier=1,
            engine="b70-universal",
            architecture="qwen4exp",
            aliases=["qwen4", "qwen4-35b", "qwen4-35b-a3b-ud-q4-k-xl"],
            summary="UD-Q4_K_XL and GSQ-RCO-IQ3_S GGUFs or XeBit4 safetensors on native Xe2 Arcane. "
                    "Lossless FP16 KV by default, optional balanced/speed modes and chatml_qwen tool calls. "
                    "Use adaptive MTP or --dflash <dir> with nxtlvltech/DBlaze-FT-Qwen4-35B-A3B "
                    "(preferred for XeBit4 and agent/tool-calling) or RadixArk/Qwen4-35B-A3B-Dflash2 "
                    "(preferred for non-agentic GGUF workloads).",
            verified_tps="v2.0 sweep (gen 256, ctx 8K, 3-prompt mean; Balanced is lossy), DFlash-2: 250.7 lossless / 277.9 balanced / 301.7 speed tok/s (1x) | 327.2 / 377.0 / 437.8 (2x) | LocalMaxxing v1.1 (4K ctx, FP16 KV): 165.13 (1x), 202.30 (2x), 262.27 (4x)",
            min_b70_cards=1,
            hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
            files=[
                ModelFileSpec(
                    filename="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                    hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
                    revision="85a51187d937d87d799be9a10fa30732ee31432c",
                    bytes_size=24719106144,
                    sha256="c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
                    role="main",
                    hf_subdir="UD-Q4_K_XL",
                ),
                ModelFileSpec(
                    filename="Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                    hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
                    revision="85a51187d937d87d799be9a10fa30732ee31432c",
                    bytes_size=11520258240,
                    sha256="419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                    role="shard",
                    hf_subdir="UD-Q4_K_XL",
                ),
                ModelFileSpec(
                    filename="mmproj-BF16.gguf",
                    hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
                    role="vision",
                ),
            ],
            release=B70_RUNTIME_RELEASE,
        ),
        *_qwen4_variants(),
        ModelEntry(
            id="glm-4.7-flash-ud-q4-k-xl",
            name="GLM-4.7-Flash (UD-Q4_K_XL)",
            tier=1,
            engine="b70-universal",
            architecture="deepseek2",
            summary="17.5 GB GGUF. Arcane MLA MoE on 1, 2 or 4 B70s.",
            hf_repo="unsloth/GLM-4.7-Flash-GGUF",
            files=[ModelFileSpec(
                filename="GLM-4.7-Flash-UD-Q4_K_XL.gguf",
                hf_repo="unsloth/GLM-4.7-Flash-GGUF",
                revision="0d32489ecb9db6d2a4fc93bd27ef01519f95474d",
                bytes_size=17520169312,
            )],
            size_bytes=17520169312,
            release=B70_UNIVERSAL_RELEASE,
        ),
        ModelEntry(
            id="deepseek-coder-v2-lite-q4-k-m",
            name="DeepSeek-Coder-V2-Lite-Instruct (Q4_K_M)",
            tier=1,
            engine="b70-universal",
            architecture="deepseek2",
            summary="10.4 GB GGUF. Arcane MLA MoE on 1, 2 or 4 B70s.",
            hf_repo="bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
            files=[ModelFileSpec(
                filename="DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
                hf_repo="bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
                revision="8f248fa2072348f77a8bc37754e470de1f61866e",
                bytes_size=10364416768,
            )],
            size_bytes=10364416768,
            release=B70_UNIVERSAL_RELEASE,
        ),
        ModelEntry(
            id="deepseek-v4.1-flash",
            name="DeepSeek-V4.1-Flash-1017 (UD-IQ2_XXS + DSpark)",
            tier=1,
            engine="b70-universal",
            architecture=DEEPSEEK41_ARCH,
            aliases=["deepseek41", "dsv41", "deepseek-v4.1", "deepseek-v4.1-flash-1017",
                     "deepseek-v4.1-flash-1017-ud-iq2-xxs"],
            summary="384-expert MoE on native Xe2 Arcane, 1..8 B70s with Wave-22U (one sequence). "
                    "153.9 GiB GPU backbone (shards 1-5) + 125.9 GiB Q5_K Engram table (shard 6) memory-mapped "
                    "from NVMe. FP16 KV in every mode: lossless by default, opt-in balanced keeps FP16 KV (no Q8_0 "
                    "KV; speed runs as balanced). DSpark-MXFP4 block drafter auto-attached with --draft (--spec 1..5, "
                    "default 5; --spec 0 or --no-drafter runs the plain target).",
            verified_tps="v2.0 sweep (6xB70 EP=6, DSpark-MXFP4 --spec 5): 42.5 lossless / 69.5 balanced tok/s mean decode | "
                         "Wave-18M lab: 72.1 tok/s mean decode",
            min_b70_cards=DEEPSEEK41_MIN_CARDS,
            hf_repo="unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
            files=[
                ModelFileSpec(
                    filename="DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf",
                    hf_repo="unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
                    revision="2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba",
                    bytes_size=5780923,
                    sha256="22ad51c224e499883c1a753ad35719af44c296bbc8bcb9c931de6bdf950fa3aa",
                    role="main",
                    hf_subdir="UD-IQ2_XXS",
                ),
                *[
                    ModelFileSpec(
                        filename=f"DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-{index:05d}-of-00006.gguf",
                        hf_repo="unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
                        revision="2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba",
                        bytes_size=size,
                        sha256=sha,
                        role=role,
                        hf_subdir="UD-IQ2_XXS",
                    )
                    for index, size, sha, role in (
                        (2, 49955895008, "6880d0483490504a530b72686d79c92daa46e58ca5b71763bbfa3778d8a6131a", "shard"),
                        (3, 49950675200, "04b3ec7947255efaf789da77557da9180e93128948644828798d07b8a6e7a60a", "shard"),
                        (4, 48971469632, "318762f39cd7ebf03e3d7b30feaf938fab0464a9c2d6c0e0e99fc030bbfcd820", "shard"),
                        (5, 16419622240, "34fa48fbe2237b1b71a4f18a04bbe10946f6b1c76b7bbff21c76da630da677b6", "shard"),
                        # The Engram table (per_layer_token_embd) stays on NVMe: required, but never counted as VRAM.
                        (6, 135172021792, "406103485a7a7193337adee38b7178d3b636940aaa3ca033bc91e0d3687e3031", "engram"),
                    )
                ],
                ModelFileSpec(
                    filename="dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf",
                    hf_repo="unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
                    revision="2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba",
                    bytes_size=7976914240,
                    sha256="6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a",
                    role="drafter",
                ),
            ],
            size_bytes=5780923 + 49955895008 + 49950675200 + 48971469632 + 16419622240 + 135172021792,
            release=B70_RUNTIME_RELEASE,
        ),
        ModelEntry(
            id="deepseek-v4.1-flash-1214",
            name="DeepSeek-V4.1-Flash-1214 (Unsloth UD-IQ2_XXS v3.1 + MXFP8 Engram + DSpark)",
            tier=1,
            engine="b70-universal",
            architecture=DEEPSEEK41_ARCH,
            aliases=["deepseek41-1214", "dsv41-1214", "deepseek-v4.1-flash-1214-unsloth", "dsv41-1214-ud-iq2xxs"],
            summary="DeepSeek-V4.1-Flash-1214 Unsloth UD-IQ2_XXS (v3.1) on native Xe2 Arcane v2.3-universal (1..8 B70s with "
                    "3-tier VRAM/host-RAM/O_DIRECT NVMe offload, one sequence, FP16 KV in every mode). 153.95 GiB GPU "
                    "backbone (shards 00001..00005) + 188.83 GiB lossless --ple MXFP8 Engram memory-mapped from NVMe, "
                    "supporting dspark-Q8_0 (managed default), DSpark-MRE-IQ2_XXS, BF16 DSpark (--spec 1..5, default 5) "
                    "with DDTree, and --lookup 1..5.",
            verified_tps="v2.3 / Wave-22M..22W (UD-IQ2_XXS + MXFP8 + dspark-Q8_0 --spec 5): 6x 32K gen=256 "
                         "62.88 lossless 0-ULP (76.21 code / 70.06 math / 42.36 prose; 320.53 P4096) / 97.58 balanced "
                         "(124.38 code / 110.42 math / 57.95 prose; 1,658.91 P8192); 8K gen=64 warm .xeh: "
                         "6x 67.76/107.46, 5x 59.03/83.19, 4x 54.15/66.42 (533.01 P512), 3x 21.94/23.83, "
                         "2x 9.25/9.36, 1x 3.91 code, asym 14.53/14.88 tok/s",
            min_b70_cards=DEEPSEEK41_MIN_CARDS,
            hf_repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
            files=[
                ModelFileSpec(
                    filename="DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
                    hf_repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                    revision="d84dcdef7b153330554f89c54070152486b12b8f",
                    bytes_size=5782365,
                    sha256="a8c9b1b8f47f2fbc3075988a8018fc18a65bb927c86aad9315143db7c36544d0",
                    role="main",
                    hf_subdir="UD-IQ2_XXS",
                ),
                *[
                    ModelFileSpec(
                        filename=f"DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-{index:05d}-of-00006.gguf",
                        hf_repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                        revision="d84dcdef7b153330554f89c54070152486b12b8f",
                        bytes_size=size,
                        sha256=sha,
                        role="shard",
                        hf_subdir="UD-IQ2_XXS",
                    )
                    for index, size, sha in (
                        (2, 49955898528, "65de4f0f898ee8068f0817e8114f999dea63f4e06d51438632f0251a0f5627b0"),
                        (3, 49950677152, "bc677326ac1815424a424648bba16b00c9af13b1282c3ba9f45067f1265dd993"),
                        (4, 48971472032, "0ecbbb359fd4a513054055601ecd1b10b45d4fd8919960495f9aadeb7aafedb0"),
                        (5, 16419623840, "0ad37bcc349a6b025b689431a88cf6c90e60b2e7aa1649ba186225444c588773"),
                    )
                ],
                ModelFileSpec(
                    filename="DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file",
                    hf_repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                    revision="d84dcdef7b153330554f89c54070152486b12b8f",
                    bytes_size=202758032592,
                    sha256="74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80",
                    role="engram",
                    hf_subdir="engram",
                ),
                ModelFileSpec(
                    filename="dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
                    hf_repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                    revision="d84dcdef7b153330554f89c54070152486b12b8f",
                    bytes_size=7976914912,
                    sha256="adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887",
                    role="drafter",
                ),
            ],
            size_bytes=368061486509,
            release=B70_RUNTIME_RELEASE,
        ),
        ModelEntry(
            id="deepseek-v4.1-flash-1214-gsq",
            name="DeepSeek-V4.1-Flash-1214 (GSQ-RCO-IQ2_XXS + DSpark)",
            tier=1,
            engine="b70-universal",
            architecture=DEEPSEEK41_ARCH,
            aliases=["deepseek41-1214-gsq", "dsv41-1214-gsq"],
            summary="DeepSeek-V4.1-Flash-1214 GSQ-RCO-IQ2_XXS on native Xe2 Arcane (1..8 B70s with Wave-22U, one sequence, FP16 KV "
                    "in every mode). 128.8 GiB GPU backbone (shards 1-2 & 4-7) + 103.0 GiB IQ4_NL Engram table (shard 3, "
                    "or standalone --ple lossless MXFP8 Engram) memory-mapped from NVMe, paired with DSpark-BF16 (--spec 1..5, default 5).",
            verified_tps="v2.1 / Wave-21N (6x B70 EP=6, DSpark --spec 5): 57.2 lossless / 99.9 balanced tok/s mean decode "
                         "(1,375.1 P2048 / 1,397.1 P8192 Balanced prefill; 2.19 ms HostCache)",
            min_b70_cards=DEEPSEEK41_MIN_CARDS,
            hf_repo="AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
            files=[
                ModelFileSpec(
                    filename="DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf",
                    hf_repo="AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
                    bytes_size=5779232,
                    sha256="6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff",
                    role="main",
                    hf_subdir="IQ2_XXS",
                ),
                *[
                    ModelFileSpec(
                        filename=f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-{index:05d}-of-00007.gguf",
                        hf_repo="AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
                        bytes_size=size,
                        sha256=sha,
                        role=role,
                        hf_subdir="IQ2_XXS",
                    )
                    for index, size, sha, role in (
                        (2, 455086304, "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84", "shard"),
                        # Shard 3 holds per_layer_token_embd (IQ4_NL Engram table), memory-mapped from NVMe (or replaced via --ple).
                        (3, 110595290592, "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93", "engram"),
                        (4, 37857465952, "fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09", "shard"),
                        (5, 37282531776, "fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417", "shard"),
                        (6, 36755743168, "94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3", "shard"),
                        (7, 26039645760, "5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e", "shard"),
                    )
                ],
                ModelFileSpec(
                    filename="DeepSeek-V4.1-Flash-1214-DSpark.gguf",
                    hf_repo="AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
                    bytes_size=8506279680,
                    sha256="d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c",
                    role="drafter",
                ),
            ],
            size_bytes=5779232 + 455086304 + 110595290592 + 37857465952 + 37282531776 + 36755743168 + 26039645760,
            release=B70_RUNTIME_RELEASE,
        ),
        _unsloth_dsv41_1214_entry(
            "UD-IQ1_S", ["dsv41-1214-ud-iq1-s", "dsv41-1214-iq1s", "deepseek41-1214-iq1s"],
            (5782365, 49120285760, 48899707968, 24358546240, 110595290592),
            "The backbone fits entirely in VRAM on 4 B70s.",
        ),
        _unsloth_dsv41_1214_entry(
            "UD-IQ1_M", ["dsv41-1214-ud-iq1-m", "dsv41-1214-iq1m", "deepseek41-1214-iq1m"],
            (5782365, 49707334240, 49292779104, 40803169120, 110595290592),
            "Use 4 B70s with --embed-host and light Tier-1 offload, or 5 B70s for the full backbone in VRAM.",
        ),
        _unsloth_dsv41_1214_entry(
            "UD-Q2_K_XL", ["dsv41-1214-ud-q2-k-xl", "dsv41-1214-q2kxl"],
            (5782365, 48556572320, 49676109472, 49739174048, 49896202912, 1747692448, 135172021792),
        ),
        _unsloth_dsv41_1214_entry(
            "UD-IQ3_XXS", ["dsv41-1214-ud-iq3-xxs", "dsv41-1214-iq3xxs"],
            (5782365, 48879762784, 48980484448, 48920697696, 49790587232, 36874497632, 161284798692),
        ),
        _unsloth_dsv41_1214_entry(
            "UD-IQ3_S", ["dsv41-1214-ud-iq3-s", "dsv41-1214-iq3s"],
            (5782365, 49598749024, 47674987872, 49079797088, 49992825696, 47598879072, 18395215456, 161284798692),
        ),
        _unsloth_dsv41_1214_entry(
            "UD-Q3_K_XL", ["dsv41-1214-ud-q3-k-xl", "dsv41-1214-q3kxl", "deepseek41-1214-q3kxl"],
            (5782365, 48856798016, 48089733952, 49795071296, 49964721728, 49332670272, 36265845312, 208902215392),
            "262.9 GiB backbone runs via 3-tier offload on 4x-6x B70 with standalone MXFP8 Engram and --xeh.",
            sha256s=(
                "2592bc1df9513b5ad819e3e547e417d92217955001ac380cc2835c4517eb7be4",
                "11b85bdcd8a186e6d0e51c44fea30e36a74840b897aa7c7c4a9c9ca3c1e1c140",
                "6796b8f563d71ec1f7f1caf4d1fe75301fd147d4686796210eec52b87105a1f6",
                "c7ba1d06fadec516e89ffe81a7345b7adb62b8f2c199f4d8b3412033c5f28a1f",
                "e8443f796cde5bf626ed236d8aaff99324583dc1c074c30cef2479450b32ddaa",
                "4bf4b07ec6e4b95baa3c5aa2e6dd90bddd0ea41057aa73bfd4e6f038d4a39b74",
                "ad89b5e31196af97bf07ce89562c4b688dafd878bf11de9ac8ca60c6ac2dc51a",
                "49f4e08b1ec663f37c2f24bd96e6eba19c6d5da2c4c6821c5a7e87121df301cc",
            ),
            verified_tps="Wave-23A (Gen5 NVMe, engram-MXFP8 + DSpark Q8_0 --spec 5, warm .xeh, 0-ULP): "
                         "6x B70 decode-warm: 36.62 lossless (50.28 code, 51.40 restored) / 36.28 balanced (62.46 code) tok/s; "
                         "combined warm (0.5%-0.9% miss, P512): 16.55 lossless (76.58 P512) / 21.28 balanced (124.61 P512) tok/s | "
                         "4x B70 (--embed-host, 122.3 GiB VRAM): 6.95 lossless (43.15 P512) / 6.91 balanced (49.18 P512) tok/s",
        ),
        _unsloth_dsv41_1214_entry(
            "UD-Q4_K_XL", ["dsv41-1214-ud-q4-k-xl", "dsv41-1214-q4kxl", "deepseek41-1214-q4kxl"],
            (5782086, *(48129640000,) * 6, 208902215392, 9165923392),
        ),
        _unsloth_dsv41_1214_entry(
            "UD-Q8_K_XL", ["dsv41-1214-ud-q8-k-xl", "dsv41-1214-q8kxl"],
            (*_DSV41_Q8_PREFIX, 202758032592, 16835109952),
        ),
        _unsloth_dsv41_1214_entry(
            "Q8_0", ["dsv41-1214-q8-0", "dsv41-1214-q8", "deepseek41-1214-q8"],
            (*_DSV41_Q8_PREFIX, 208902215392, 16835109952),
        ),
        _unsloth_dsv41_1214_entry(
            "BF16", ["dsv41-1214-bf16", "deepseek41-1214-bf16"],
            (*_DSV41_Q8_PREFIX, 202758032592, 16835109952),
            "Native MXFP4 experts and BF16 dense weights with standalone MXFP8 Engram.",
        ),
        ModelEntry(
            id="ornith-1.5-35b-a3b-q4-k-m",
            name="Ornith-1.5-35B-A3B (Q4_K_M)",
            tier=1,
            engine="b70-universal",
            architecture="qwen35moe",
            summary="21.7 GB GGUF. Arcane Qwen3.5 MoE on 1, 2 or 4 B70s. Embedded blk.40 MoE MTP is on by default "
                    "(--mtp 2, no --draft file; --mtp 0 turns it off).",
            verified_tps="Wave-16C, embedded MTP --mtp 2, lossless FP16 KV (256/256 bit-exact): 161.42 tok/s (1x) | "
                         "210.68 tok/s (4x TP=4)",
            hf_repo="ornith-ai/Ornith-1.5-35B-A3B-GGUF",
            files=[
                ModelFileSpec(
                    filename="Ornith-1.5-35B-Q4_K_M.gguf",
                    hf_repo="ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                    revision="fbbaed45c2f0e200276ffa51701a24d45dc7f57e",
                    bytes_size=21713462848,
                    sha256="ca6ea26329c88b78ffd90a85163be2e746c2fafd1024f56db47e499f117f9a7f",
                ),
                ModelFileSpec(
                    filename="mmproj-Ornith-1.5-35B-BF16.gguf",
                    hf_repo="ornith-ai/Ornith-1.5-35B-A3B-GGUF",
                    role="vision",
                ),
            ],
            size_bytes=21713462848,
            release=B70_UNIVERSAL_RELEASE,
        ),
        ModelEntry(
            id="qwen3.8-27b-q4km",
            name="Qwen3.8-27B (Q4_K_M)",
            tier=1,
            engine="b70-universal",
            architecture="qwen35",
            aliases=["qwen38-27b", "qwen3.8-27b", "qwen38-27b-q4km-tp1-b70"],
            summary="Native Xe2 B70 Runtime (hybrid Gated DeltaNet + Full Attention, FP16 & Q8_0 KV, 1x/2x/4x TP). Direct b70_engine/universal_server.py supports nextn MTP (--draft, depth 1..4), Qwen3.x-VL mmproj with native 3D M-RoPE (v1.6+), and chatml_qwen tool calls.",
            verified_tps="v2.0 sweep (gen 256, ctx 8K, 3-prompt mean; Balanced is lossy), nextn MTP --spec 3: 53.9 lossless / 67.3 balanced tok/s (1x) | 85.0 / 100.3 (2x TP=2) | no drafter: 16.6 (1x), 23.6 (2x)",
            min_b70_cards=1,
            hf_repo="unsloth/Qwen3.8-27B-GGUF",
            files=_qwen38_files("UD-Q4_K_M", 16564259744),
            size_bytes=16564259744,
            release=B70_RUNTIME_RELEASE,
        ),
        ModelEntry(
            id="qwen3.8-27b-q8",
            name="Qwen3.8-27B (Q8_0)",
            tier=1,
            engine="b70-universal",
            architecture="qwen35",
            aliases=["qwen38-27b-q8", "qwen38-27b-q8-tp1-b70"],
            summary="Native Xe2 B70 Runtime (hybrid Gated DeltaNet + Full Attention, ~418 GB/s 1x, 1x/2x/4x TP). Direct b70_engine/universal_server.py supports nextn MTP (--draft, depth 1..4), Qwen3.x-VL mmproj with native 3D M-RoPE (v1.6+), and chatml_qwen tool calls.",
            verified_tps="14.5 tok/s (1x) | 21.1 tok/s (2x TP=2)",
            min_b70_cards=1,
            hf_repo="unsloth/Qwen3.8-27B-GGUF",
            files=_qwen38_files("Q8_0", 29047086048),
            size_bytes=29047086048,
            release=B70_RUNTIME_RELEASE,
        ),
        _native_entry(
            "qwen3.8-27b-iq4xs", "Qwen3.8-27B (UD-IQ4_XS)", "qwen35",
            ["qwen38-27b-iq4xs", "qwen3.8-27b-ud-iq4-xs"], _qwen38_files("UD-IQ4_XS", 14352911264),
            "Qwen3.8 with an optional Q4_0 MTP drafter and BF16 vision projector.",
        ),
        _gemma_e4b_entry("UD-Q8_K_XL", 8711507072, ["gemma4-e4b", "gemma-4-e4b-it", "gemma4-e4b-q8"]),
        _gemma_e4b_entry("Q4_K_M", 4977171584, ["gemma4-e4b-q4km", "gemma-4-e4b-it-q4km"]),
        _native_entry(
            "ternary-bonsai-2.5-27b", "Ternary-Bonsai-2.5-27B (PTQ1_0)", "qwen35",
            ["bonsai", "bonsai-27b", "ternary-bonsai", "ternary-bonsai-2.5-27b-ptq1-0"],
            [
                ModelFileSpec("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", bonsai, bonsai_rev, 6232818944),
                ModelFileSpec("Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", bonsai, bonsai_rev, 931145856, role="vision"),
            ],
            "Ternary PTQ1_0 GGUF with embedded MTP and optional BF16 vision projector.",
        ),
        _native_entry(
            "minicpm5-2b", "MiniCPM5-2B (Q4_K_M)", "minicpm5", ["minicpm5", "minicpm5-2b-q4km"],
            [ModelFileSpec("MiniCPM5-2B-Q4_K_M.gguf", minicpm, minicpm_rev, 1561318368)],
        ),
        _native_entry(
            "minicpm5-2b-q8", "MiniCPM5-2B (Q8_0)", "minicpm5", ["minicpm5-q8"],
            [ModelFileSpec("MiniCPM5-2B-Q8_0.gguf", minicpm, minicpm_rev, 2679710688)],
        ),
        _native_entry(
            "lfm3-1.7b", "LFM3-1.7B (NVFP4)", "lfm3", ["lfm3", "lfm3-1.7b-nvfp4"],
            [ModelFileSpec("LFM3-1.7B-NVFP4.gguf", lfm3, lfm3_rev, 1280019776)],
        ),
        _native_entry(
            "lfm3-1.7b-q8", "LFM3-1.7B (Q8_0)", "lfm3", ["lfm3-q8"],
            [ModelFileSpec("LFM3-1.7B-Q8_0.gguf", lfm3, lfm3_rev, 1846238496)],
        ),
        _native_entry(
            "lfm2.5-8b-a1b", "LFM2.5-8B-A1B (Q4_K_M)", "lfm2moe",
            ["lfm2.5", "lfm2.5-8b", "lfm25-8b-a1b"],
            [ModelFileSpec("LFM2.5-8B-A1B-Q4_K_M.gguf", "LiquidAI/LFM2.5-8B-A1B-GGUF",
                           "49c14831707011e64d70b2ebd8462ba08d608434", 5155564768)],
        ),
        _native_entry(
            "lfm2.5-24b-a2b", "LFM2.5-24B-A2B (Q4_K_M)", "lfm2moe",
            ["lfm2.5-24b", "lfm25-24b-a2b"],
            [ModelFileSpec("LFM2.5-24B-A2B-Q4_K_M.gguf", "LiquidAI/LFM2.5-24B-A2B-GGUF",
                           "d790f111166905bfb36a81e12a403701ac23a1ca", 14526258464)],
        ),
        ModelEntry(
            id="gemma-4-12b",
            name="Gemma 4 12B-it (Q8_0)",
            tier=1,
            engine="b70-universal",
            architecture="gemma4",
            aliases=["gemma4-12b", "gemma-4-12b-it"],
            summary="Native Xe2 B70 Runtime (dense Gemma 4 SWA + Global HD=512, FP16 & Q8_0 KV). Direct b70_engine/universal_server.py supports Gemma-4 MTP (--draft) and gemma4 tool calls.",
            verified_tps="30.7 tok/s (1x, ~389 GB/s)",
            min_b70_cards=1,
            hf_repo="",
            files=[
                ModelFileSpec(filename="gemma-4-12B-it-Q8_0.gguf", hf_repo="", role="main"),
            ],
            release=B70_RUNTIME_RELEASE,
        ),
        ModelEntry(
            id="qwen3.5-9b",
            name="Qwen3.5-9B (Q8_0)",
            tier=1,
            engine="b70-universal",
            architecture="qwen35",
            aliases=["qwen35-9b", "qwen3.5-9b-q8"],
            summary="Native Xe2 B70 Runtime (hybrid Gated DeltaNet, FP16 & Q8_0 KV, 1x/2x/4x TP). Direct b70_engine/universal_server.py supports nextn MTP (--draft, depth 1..4), Qwen3.x-VL mmproj with native 3D M-RoPE (v1.6+), and chatml_qwen tool calls.",
            verified_tps="45.0 tok/s (1x, ~405 GB/s)",
            min_b70_cards=1,
            hf_repo="unsloth/Qwen3.5-9B-GGUF",
            files=[
                ModelFileSpec(filename="Qwen3.5-9B-Q8_0.gguf", hf_repo="unsloth/Qwen3.5-9B-GGUF", role="main"),
                ModelFileSpec(filename="mmproj-BF16.gguf", hf_repo="unsloth/Qwen3.5-9B-GGUF", role="vision"),
            ],
            release=B70_RUNTIME_RELEASE,
        ),
        *_ajax9b_entries(),
        *_agent_venus_entries(),
        *_agnes_31_flash_entries(),
        ModelEntry(
            id="qwen3.5-4b",
            name="Qwen3.5-4B (Q4_K_M + Vision Helper)",
            tier=1,
            engine="b70-universal",
            architecture="qwen35",
            aliases=["qwen35-4b", "qwen3.5-4b-q4km"],
            summary="Compact 3.5 GB native Xe2 B70 VLM (hybrid Gated DeltaNet + Xe2 XMX DPAS ViT + 3D M-RoPE, 1080p OCR & browser-UI helper via --vision / --vision-helper).",
            min_b70_cards=1,
            hf_repo="unsloth/Qwen3.5-4B-GGUF",
            files=[
                ModelFileSpec(filename="Qwen3.5-4B-Q4_K_M.gguf", hf_repo="unsloth/Qwen3.5-4B-GGUF", role="main"),
                ModelFileSpec(filename="mmproj-BF16.gguf", hf_repo="unsloth/Qwen3.5-4B-GGUF", role="vision"),
            ],
            release=B70_RUNTIME_RELEASE,
        ),
        ModelEntry(
            id="lfm2-vl-1.6b",
            name="LFM2-VL-1.6B (Q8_0 + Vision)",
            tier=1,
            engine="b70-universal",
            architecture="lfm2",
            aliases=["lfm2-vl", "lfm2-vl-1.6b-q8"],
            summary="Ultra-fast <1.3 GB native Xe2 B70 edge VLM (LFM2 hybrid short-conv/GQA text + SigLIP2 NaFlex ViT on Xe2 XMX DPAS, single-tile dynamic aspect up to 1024 image tokens) for OCR and browser-UI help via --vision / --vision-helper. One card, one sequence.",
            min_b70_cards=1,
            hf_repo="LiquidAI/LFM2-VL-1.6B-GGUF",
            files=[
                ModelFileSpec(filename="LFM2-VL-1.6B-Q8_0.gguf", hf_repo="LiquidAI/LFM2-VL-1.6B-GGUF", role="main"),
                ModelFileSpec(filename="mmproj-LFM2-VL-1.6B-F16.gguf", hf_repo="LiquidAI/LFM2-VL-1.6B-GGUF", role="vision"),
            ],
            release=B70_RUNTIME_RELEASE,
        ),
        _minicpmo55_entry(),
        ModelEntry(
            id="ltx-2.5",
            name="LTX-2.5 22B (BF16 distilled audio-video)",
            tier=1,
            engine="b70-ltx25",
            architecture="ltx25",
            modality="video",
            aliases=["ltx2.5", "ltx25-video"],
            summary="Lightricks LTX-2.5 22B distilled text-to-audio-video on standalone arcane_ltx25 (BF16 safetensors). Requires 4x-6x B70 (minimum 4x B70, 4x or 6x recommended); launch via 'b70 video --model-dir <dir> --tokens-file <tokens.txt> --out <prefix>'.",
            min_b70_cards=4,
            hf_repo="Lightricks/LTX-2.5",
            files=[
                ModelFileSpec(
                    filename="diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
                    hf_repo="Lightricks/LTX-2.5",
                    role="main",
                ),
                ModelFileSpec(
                    filename="text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
                    hf_repo="Lightricks/LTX-2.5",
                    role="main",
                ),
                ModelFileSpec(
                    filename="vae/ltx-2.5-video-vae-bf16.safetensors",
                    hf_repo="Lightricks/LTX-2.5",
                    role="main",
                ),
                ModelFileSpec(
                    filename="vae/ltx-2.5-audio-vae-bf16.safetensors",
                    hf_repo="Lightricks/LTX-2.5",
                    role="main",
                ),
                ModelFileSpec(
                    filename="latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
                    hf_repo="Lightricks/LTX-2.5",
                    role="main",
                ),
            ],
            release=None,
        ),
        ModelEntry(
            id="minimax-h3",
            name="MiniMax-H3 (pruned BF16 + Qwen3-VL INT8 ConvRot audio-video)",
            tier=1,
            engine="b70-minimax-h3",
            architecture="minimax_h3",
            modality="video",
            aliases=["minimax_h3", "h3-video"],
            summary="MiniMax-H3 text-to-audio-video on standalone arcane_minimax_h3 (pruned BF16 DiT, Qwen3-VL INT8 ConvRot TE, strict FP32 VAEs, 24 fps stereo 32 kHz audio). Requires 2+ B70 cards (2 or 6 recommended; --duet pairs cards in twos); launch via 'b70 video --model minimax-h3 --model-dir <dir> --tokens-file <tokens.txt> --out <prefix>'.",
            min_b70_cards=2,
            hf_repo="Comfy-Org/MiniMax-H3",
            files=[
                ModelFileSpec(
                    filename="diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
                    hf_repo="Comfy-Org/MiniMax-H3",
                    role="main",
                ),
                ModelFileSpec(
                    filename="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    hf_repo="Comfy-Org/MiniMax-H3",
                    role="main",
                ),
                ModelFileSpec(
                    filename="vae/diffusion_pytorch_model.safetensors.index.json",
                    hf_repo="MiniMaxAI/MiniMax-H3",
                    role="main",
                ),
                ModelFileSpec(
                    filename="vae/diffusion_pytorch_model-00001-of-00003.safetensors",
                    hf_repo="MiniMaxAI/MiniMax-H3",
                    role="main",
                ),
                ModelFileSpec(
                    filename="vae/diffusion_pytorch_model-00002-of-00003.safetensors",
                    hf_repo="MiniMaxAI/MiniMax-H3",
                    role="main",
                ),
                ModelFileSpec(
                    filename="vae/diffusion_pytorch_model-00003-of-00003.safetensors",
                    hf_repo="MiniMaxAI/MiniMax-H3",
                    role="main",
                ),
                ModelFileSpec(
                    filename="audio_vae/diffusion_pytorch_model.safetensors",
                    hf_repo="MiniMaxAI/MiniMax-H3",
                    role="main",
                ),
            ],
            release=None,
        ),
    ]


def get_model_search_dirs(extra_dirs: list[str | Path] | None = None) -> list[Path]:
    dirs: list[Path] = []
    if extra_dirs:
        for d in extra_dirs:
            dirs.append(Path(d))
    if os.environ.get("B70_MODELS_DIR"):
        for part in os.environ["B70_MODELS_DIR"].split(PATH_SEPARATOR):
            if part:
                dirs.append(Path(part))
    cfg = load_config()
    for d in cfg.get("model_dirs") or []:
        if d:
            dirs.append(Path(d))
    dirs.append(get_b70_home() / "models")
    if not WINDOWS:
        dirs.extend([
            Path("/mnt/fast-ai/llm-models"),
            Path("/media/steve/extended-ssd/llm-models/migrated-bench"),
            Path("/media/steve/extended-ssd/llm-models/canary-bench"),
        ])
    dirs.extend([Path.home() / "llm-models", Path.home() / "models"])
    unique: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        s = str(d)
        if s not in seen and d.is_dir():
            seen.add(s)
            unique.append(d)
    return unique


def _model_tokens(path: Path) -> set[str]:
    """Keep model versions and sizes, ignoring sidecar roles, quantization and shard numbers."""
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", path.stem.casefold())
    stem = re.sub(r"(?<![a-z0-9])(?:ud[-_])?(?:i?q\d(?:_[a-z0-9]+)*|mxfp4|mxfp8|bf16|fp?16|fp?32)(?![a-z0-9])",
                  " ", stem)
    return set(re.findall(r"[a-z0-9]+(?:\.\d+[a-z]*)*", stem)) - {
        "mmproj", "dflash2", "dflash", "dspark", "engram", "lora", "adapter",
    }


def _find_sidecars(main_gguf: Path, files: list[ModelFileSpec] | None = None) -> tuple[str | None, str | None]:
    """Rank same-directory sidecars by model name before catalog and drafter preferences."""
    model = _model_tokens(main_gguf)
    roles = {f.filename.lower(): f.role for f in files or []}
    drafters, projectors = [], []
    for p in sorted(main_gguf.parent.glob("*.gguf")):
        if p == main_gguf:
            continue
        low = p.name.lower()
        if roles.get(low) == "lora" or _looks_like_lora_filename(low):
            continue
        if roles.get(low) in ("drafter", "drafter_alt") or "dflash" in low or "dspark" in low:
            drafters.append(p)
        elif roles.get(low) == "vision" or "mmproj" in low:
            projectors.append(p)

    def rank(p: Path) -> tuple[bool, int, int, bool, bool, bool]:
        tokens = _model_tokens(p)
        low = p.name.lower()
        # A generic mmproj is a better fallback than one naming a different model size.
        return (tokens <= model or model <= tokens, len(tokens & model), -len(tokens - model),
                "dflash2" in low, "dflash" in low, low in roles)

    def best(candidates: list[Path]) -> str | None:
        hit = max((p for p in candidates if p.is_file()), key=rank, default=None)
        return str(hit) if hit else None

    return best(drafters), best(projectors)


def _find_lora_sidecar(main_gguf: Path, files: list[ModelFileSpec] | None = None) -> str | None:
    """Locate the first declared role='lora' companion beside main_gguf or in spec.hf_subdir."""
    if not files:
        return None
    for spec in files:
        if spec.role != "lora":
            continue
        names = (*spec.local_filenames, spec.filename)
        folders = [main_gguf.parent]
        if spec.hf_subdir:
            folders.append(main_gguf.parent / spec.hf_subdir)
        for folder in folders:
            for fname in names:
                cand = folder / fname
                try:
                    if cand.is_file():
                        return str(cand)
                except OSError:
                    continue
    return None


def _dflash2_config(path: str | Path | None) -> dict | None:
    """Broad directory recognition, including incompatible DFlash variants."""
    if not path:
        return None
    try:
        directory = Path(path).expanduser()
        config = directory / "config.json"
        if not directory.is_dir() or not config.is_file():
            return None
        cfg = json.loads(config.read_text(encoding="utf-8"))
        architectures = cfg.get("architectures") if isinstance(cfg, dict) else None
        if (isinstance(architectures, list) and "DFlash2DraftModel" in architectures
                and any(p.suffix.lower() == ".safetensors" and p.is_file() for p in directory.iterdir())):
            return cfg
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def is_dflash2_dir(path: str | Path | None) -> bool:
    """Recognize a DFlash directory so it cannot be mistaken for a target."""
    return _dflash2_config(path) is not None


def qwen4_dflash_config_error(path: str | Path | None) -> str | None:
    """Check basic native Qwen4 geometry; the worker still validates all tensors."""
    cfg = _dflash2_config(path)
    if cfg is None:
        return "expected config.json with DFlash2DraftModel and local .safetensors weights"
    if cfg["architectures"] != ["DFlash2DraftModel"]:
        return 'config architectures must be ["DFlash2DraftModel"]'
    # Match DFlash2Expect in arcane/include/loaders/safetensors.hpp.
    for key, expected in (
        ("hidden_size", 2048), ("intermediate_size", 6144), ("num_hidden_layers", 5),
        ("num_attention_heads", 16), ("num_key_value_heads", 2), ("head_dim", 128),
        ("vocab_size", 248320), ("sliding_window", 2048),
    ):
        value = cfg.get(key)
        if type(value) is not int or value != expected:
            return f"config {key} must be {expected} (got {value!r})"
    return None


def is_qwen4_dblaze_v4_dir(path: str | Path) -> bool:
    """A V4 name on either the link or its target makes this drafter opt-in."""
    directory = Path(path).expanduser()
    names = [directory.name.lower()]
    try:
        names.append(directory.resolve().name.lower())
    except (OSError, RuntimeError):
        pass
    # These substrings also cover B-Line-DBlaze-V4 and B_Line_DBlaze_V4.
    return any("dblaze-v4" in name or "dblaze_v4" in name for name in names)


def find_qwen4_dflash_dirs(
    model_path: str | Path | None, *, prefer_dblaze: bool = True, resolve_paths: bool = True,
    include_optin_v4: bool = False,
) -> list[str]:
    """Search beside the target or quant folder. Only an explicit V4 search includes V4."""
    if not model_path:
        return []
    rp = Path(model_path).expanduser().resolve()
    parents = [rp.parent]
    if rp.is_file() and rp.suffix.lower() == ".gguf":
        quant_prefixes = ("ud-", "ud_", "q", "iq", "bf16", "fp16", "fp32")
        if rp.parent.name.lower().startswith(quant_prefixes) or "qwen4" in rp.parent.parent.name.lower():
            parents.append(rp.parent.parent)
    elif not rp.is_dir():
        return []

    matches = []
    for parent in parents:
        try:
            for d in parent.iterdir():
                try:
                    resolved = d.resolve() if d.is_symlink() else d
                except (OSError, RuntimeError):
                    continue
                names = (d.name.lower(), resolved.name.lower())
                if resolved == rp or not any(tag in name for name in names for tag in ("qwen4", "dflash", "dblaze")):
                    continue
                if any("qwen38" in name or "qwen3.8" in name for name in names):
                    continue
                is_optin_v4 = is_qwen4_dblaze_v4_dir(d)
                if is_optin_v4 and not include_optin_v4:
                    continue
                if qwen4_dflash_config_error(d) is None:
                    is_dblaze = any("dblaze" in name for name in names)
                    matches.append((is_dblaze != prefer_dblaze, is_optin_v4, names[0],
                                    str(resolved if resolve_paths else d)))
        except OSError:
            continue
    return list(dict.fromkeys(path for _, _, _, path in sorted(matches)))


_QUANT_DIR_PREFIXES = ("ud-", "ud_", "q", "iq", "bf16", "fp16", "fp32")


def find_dspark_drafter(model_path: str | Path | None) -> str | None:
    """The DeepSeek-V4.1 DSpark drafter GGUF for a deepseek41 target, or None.

    Searches beside the target and, when the target sits in a quant folder (``UD-IQ2_XXS/``), one folder up: the
    Unsloth layout keeps ``dspark-*.gguf`` (and ``mmproj-*.gguf``) in the repository root. Only a ``dspark`` file whose
    model name matches the target's (quantization and shard numbers ignored) qualifies, so an Inkling-2 DSpark file, a
    nameless ``dspark.gguf``, a projector or a target shard never attaches. Exact-name matches win; same-folder matches win ties."""
    if not model_path:
        return None
    path = Path(model_path).expanduser()
    if not path.is_file() or path.suffix.lower() != ".gguf":
        return None
    target = _model_tokens(path)
    if not target:
        return None
    parents = [path.parent]
    if (path.parent.name.lower().startswith(_QUANT_DIR_PREFIXES)
            or "deepseek" in path.parent.parent.name.lower()) and path.parent.parent != path.parent:
        parents.append(path.parent.parent)
    matches: list[tuple[bool, int, str, Path]] = []
    for depth, parent in enumerate(parents):
        try:
            candidates = sorted(parent.glob("*.gguf"))
        except OSError:
            continue
        for cand in candidates:
            low = cand.name.lower()
            if "dspark" not in low or "mmproj" in low or cand == path or not cand.is_file():
                continue
            tokens = _model_tokens(cand)
            if tokens and (tokens <= target or target <= tokens):
                matches.append((tokens != target, depth, low, cand))
    return str(min(matches)[3]) if matches else None


def find_dsv41_engram_ple(model_path: str | Path | None) -> str | None:
    """Discover a standalone DeepSeek-V4.1 Engram PLE sidecar (.gguf or .gguf_file), or None."""
    if not model_path:
        return None
    raw = Path(model_path).expanduser()
    if not raw.is_file() or raw.suffix.lower() != ".gguf":
        return None
    target = _model_tokens(raw)
    if not target:
        return None
    base_dir = raw.parent.resolve()
    search_dirs: list[tuple[int, Path]] = [(0, base_dir), (1, base_dir / "engram")]
    if (base_dir.name.lower().startswith(_QUANT_DIR_PREFIXES)
            or "deepseek" in base_dir.parent.name.lower()) and base_dir.parent != base_dir:
        search_dirs.extend(((2, base_dir.parent), (3, base_dir.parent / "engram")))
    matches: list[tuple[bool, int, str, Path]] = []
    for depth, folder in search_dirs:
        if not folder.is_dir():
            continue
        try:
            candidates = sorted(folder.iterdir())
        except OSError:
            continue
        for cand in candidates:
            low = cand.name.lower()
            if "engram" not in low or not (low.endswith(".gguf") or low.endswith(".gguf_file")):
                continue
            if _SPLIT_SHARD_RE.search(cand.name) or cand == raw or not cand.is_file():
                continue
            tokens = _model_tokens(cand)
            if tokens != target:
                continue
            # Don't let a nearer placeholder hide a usable table. Read only
            # the fixed GGUF header; the runtime still validates tensor data.
            try:
                with cand.open("rb") as fh:
                    header = fh.read(24)
            except OSError:
                continue
            if len(header) != 24 or not header.startswith(_gguf.GGUF_MAGIC):
                continue
            version, tensor_count = struct.unpack("<IQ", header[4:16])
            if version not in (1, 2, 3) or tensor_count == 0:
                continue
            matches.append(("mxfp8" not in low, depth, low, cand))
    return str(min(matches)[3]) if matches else None


_QWEN4_PLE_NAME = re.compile(r"Qwen4-35B-A3B-(?:ngram|engram)-.+\.gguf(?:_file)?", re.I)


def _qwen4_embedding_shard(primary: Path) -> Path | None:
    """Return the implicit embedding shard name for a two-part Qwen4 GGUF."""
    split = _SPLIT_SHARD_RE.search(primary.name)
    if not split or split.groups() != ("00001", "00002"):
        return None
    return primary.with_name(primary.name[:split.start()] + "-00002-of-00002.gguf")


def qwen4_implicit_embedding(primary: Path, spec: ModelFileSpec) -> Path | None:
    """Accept a numbered GSQ table or a Q4 symlink to a different n-gram quant."""
    sibling = _qwen4_embedding_shard(primary)
    if sibling and sibling.is_file() and sibling.stat().st_size:
        if spec.role == "engram" or (sibling.is_symlink() and _QWEN4_PLE_NAME.fullmatch(sibling.resolve().name)):
            return sibling
    return None


def find_qwen4_ple(primary: Path) -> str | None:
    """Only supply a standalone n-gram table when the numbered sibling is absent."""
    sibling = _qwen4_embedding_shard(primary)
    if sibling is None or sibling.is_file():
        return None
    base = primary.parent
    folders = [base, base / "ngram", base / "engram"]
    if base.name.lower().startswith(_QUANT_DIR_PREFIXES) or "qwen4" in base.parent.name.lower():
        folders.extend((base.parent / "ngram", base.parent / "engram"))
    for folder in folders:
        for candidate in sorted(folder.glob("*.gguf*")):
            if _QWEN4_PLE_NAME.fullmatch(candidate.name) and candidate.is_file() and candidate.stat().st_size:
                return str(candidate)
    return None


def _gguf_ple(primary: Path, arch: str) -> str | None:
    if arch == "qwen4exp":
        return find_qwen4_ple(primary)
    if arch == DEEPSEEK41_ARCH:
        return find_dsv41_engram_ple(primary)
    return None


def standalone_ple_bytes(primary: Path, ple_path: str | None) -> int:
    """Count a standalone table only when it isn't already part of the split GGUF."""
    if not ple_path:
        return 0
    try:
        ple = Path(ple_path).expanduser()
        if not ple.is_file():
            return 0
        sibling = _qwen4_embedding_shard(primary)
        if sibling and sibling.is_file() and sibling.samefile(ple):
            return 0
        if _SPLIT_SHARD_RE.search(ple.name) and ple.parent.resolve() == primary.parent.resolve():
            return 0
        return ple.stat().st_size
    except OSError:
        return 0


def _gguf_sidecars(p: Path, arch: str, files: list[ModelFileSpec] | None = None) -> tuple[str | None, str | None]:
    drafter, vision = _find_sidecars(p, files)
    if vision is None and files:
        for spec in files:
            if spec.role == "vision" and spec.hf_subdir:
                candidate = p.parent / spec.hf_subdir / spec.filename
                if candidate.is_file():
                    vision = str(candidate)
                    break
    if arch == "muse-glimmer":
        # The local projector attaches automatically. DFlash-2 stays opt-in via --draft.
        return None, vision
    if arch == "qwen4exp" and drafter is None:
        drafter = next(iter(find_qwen4_dflash_dirs(p, prefer_dblaze=False)), None)
    elif arch == DEEPSEEK41_ARCH:
        # Never fall back to an unrelated same-folder drafter (e.g. an Inkling-2 dflash2/dspark file).
        drafter = find_dspark_drafter(p)
    return drafter, vision


def _scan_local_ggufs(search_dirs: list[Path]) -> list[Path]:
    ggufs: list[Path] = []
    seen: set[str] = set()
    for root in search_dirs:
        try:
            for p in root.rglob("*.gguf"):
                if not p.is_file():
                    continue
                # Avoid deep cache / blob duplicates if already seen by resolved path
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                ggufs.append(p)
        except OSError:
            continue
    return sorted(ggufs)


def _complete_shard_set(primary: Path, files: list[ModelFileSpec]) -> bool:
    try:
        for spec in files:
            if spec.is_embedding and spec.filename.startswith("Qwen4-") and _qwen4_embedding_shard(primary):
                if qwen4_implicit_embedding(primary, spec):
                    continue
                ple = find_qwen4_ple(primary)
                if ple:
                    table = Path(ple)
                    if table.name == spec.filename and spec.bytes_size and table.stat().st_size != spec.bytes_size:
                        return False
                    continue
                if spec.role == "engram":
                    return False
            if spec.role == "engram":
                candidates = [primary.parent / spec.filename]
                if spec.hf_subdir:
                    candidates.extend([
                        primary.parent / spec.hf_subdir / spec.filename,
                        primary.parent.parent / spec.hf_subdir / spec.filename,
                    ])
                ok = any(
                    p.is_file() and (not spec.bytes_size or p.stat().st_size == spec.bytes_size)
                    for p in candidates
                )
                if not ok and not _SPLIT_SHARD_RE.search(spec.filename):
                    split = _SPLIT_SHARD_RE.search(primary.name)
                    if split:
                        count = int(split[2])
                        slot = 8 if count == 9 else count
                        sib = primary.with_name(f"{primary.name[:split.start()]}-{slot:05d}-of-{count:05d}.gguf")
                        ok = sib.is_file() and sib.stat().st_size > 0
                elif not ok and spec.filename.startswith("DeepSeek-V4.1-"):
                    ple = find_dsv41_engram_ple(primary)
                    ok = bool(ple and Path(ple).stat().st_size > 0)
                if not ok:
                    return False
                continue
            path = primary if spec.role == "main" else primary.parent / spec.filename
            if not path.is_file() or (spec.bytes_size and path.stat().st_size != spec.bytes_size):
                return False
    except OSError:
        return False
    return True


def _discover_safetensors(entry: ModelEntry, roots: list[Path], ple: str | None) -> None:
    names = {entry.hf_repo.split("/")[-1].lower(), entry.hf_repo.replace("/", "--").lower()}
    shards = [spec for spec in entry.files if spec.role == "shard"]
    engram = next(spec for spec in entry.files if spec.role == "engram")
    for root in roots:
        for config in root.rglob("config.json"):
            directory = config.parent
            if directory.name.lower() not in names:
                continue
            try:
                if not _complete_shard_set(config, shards):
                    continue
                alt = directory / "ngram_bf16.gguf"
                table = directory / engram.filename
                has_int8 = table.is_file() and table.stat().st_size == engram.bytes_size
                if not (ple or has_int8 or (alt.is_file() and alt.stat().st_size)):
                    continue
                local = _safetensors_dir_entry(directory)
            except (OSError, ValueError):
                continue
            entry.local_path = local.local_path
            entry.drafter_path = local.drafter_path
            entry.vision_path = local.vision_path
            entry.ple_path = ple
            entry.size_bytes = local.size_bytes
            return


def _local_gguf_name(path: Path, meta: dict[str, Any]) -> str:
    # Some conversions set general.name to the 40-hex HF snapshot directory.
    name = meta.get("name")
    if not isinstance(name, str) or not name.strip() or re.fullmatch(r"[0-9a-fA-F]{40}", name.strip()):
        return path.stem
    return name


_COMPANION_ROLES = frozenset({
    "vision", "audio", "tts", "token2wav", "drafter", "drafter_alt", "lora", "shard", "engram",
})


def _catalog_companion_paths(base_dir: Path, entry: ModelEntry, main_subdir: str = "") -> set[str]:
    """Return resolved paths of existing catalog companion GGUFs at expected locations under base_dir."""
    found: set[str] = set()
    roots = [base_dir]
    if main_subdir and base_dir.name.lower() == main_subdir.lower() and base_dir.parent != base_dir:
        roots.append(base_dir.parent)
    for spec in entry.files:
        if spec.role not in _COMPANION_ROLES:
            continue
        names = [n for n in (*spec.local_filenames, spec.filename) if n.lower().endswith(".gguf")]
        if not names:
            continue
        for root in roots:
            folders = [root]
            if spec.hf_subdir:
                folders.append(root / spec.hf_subdir)
            for folder in folders:
                for fname in names:
                    cand = folder / fname
                    try:
                        if cand.is_file():
                            found.add(str(cand.resolve()))
                    except OSError:
                        continue
    return found


def _catalog_partial_companion_paths(entry: ModelEntry, by_name: dict[str, list[Path]]) -> set[str]:
    """Exclude companions from recognizable catalog-owned partial downloads without hiding unrelated GGUFs."""
    companions = [
        f for f in entry.files
        if f.role in _COMPANION_ROLES
        and any(n.lower().endswith(".gguf") for n in (*f.local_filenames, f.filename))
    ]
    if not companions:
        return set()
    main_names = [
        n for f in entry.files
        if f.role == "main" and f.filename != "config.json" and f.filename.lower().endswith(".gguf")
        for n in (*f.local_filenames, f.filename)
    ]
    main_tokens: set[str] = set()
    for name in main_names:
        main_tokens.update(_model_tokens(Path(name)))
    repo_dir_names = (
        {entry.hf_repo.split("/")[-1].lower(), entry.hf_repo.replace("/", "--").lower()}
        if entry.hf_repo else set()
    )

    owned_roots: set[Path] = set()
    for spec in companions:
        names = [n for n in (*spec.local_filenames, spec.filename) if n.lower().endswith(".gguf")]
        spec_tokens = _model_tokens(Path(spec.filename))
        is_model_specific = bool(main_tokens) and main_tokens <= spec_tokens
        for name in names:
            for p in by_name.get(name.lower(), []):
                if spec.hf_subdir and p.parent.name.lower() == spec.hf_subdir.lower() and p.parent.parent != p.parent:
                    base = p.parent.parent
                else:
                    base = p.parent
                if ((repo_dir_names and base.name.lower() in repo_dir_names)
                        or is_model_specific
                        or any((base / f"{mn}.part").is_file() for mn in main_names)):
                    owned_roots.add(base)

    found: set[str] = set()
    for root in owned_roots:
        found.update(_catalog_companion_paths(root, entry))
    return found


def _catalog_files_for_main(path: Path) -> list[ModelFileSpec] | None:
    """Return the built-in catalog file list if path matches a catalog main GGUF filename."""
    low = path.name.lower()
    for entry in built_in_catalog():
        for spec in entry.files:
            if spec.role == "main" and low in {n.lower() for n in (*spec.local_filenames, spec.filename)}:
                return entry.files
    return None


def discover_models(
    extra_dirs: list[str | Path] | None = None,
    *,
    allow_standalone_ple: str | None = None,
) -> list[ModelEntry]:
    """Return curated GGUF and safetensors installs (Tier 1 first) and extra local GGUFs."""
    entries = built_in_catalog()
    standalone_ok = bool(
        allow_standalone_ple and isinstance(allow_standalone_ple, str)
        and Path(allow_standalone_ple).expanduser().is_file()
    )
    search_dirs = get_model_search_dirs(extra_dirs)
    local_ggufs = _scan_local_ggufs(search_dirs)
    by_name: dict[str, list[Path]] = {}
    for path in local_ggufs:
        by_name.setdefault(path.name.lower(), []).append(path)

    matched_paths: set[str] = set()
    for entry in entries:
        omit_engram = standalone_ok and entry.architecture in ("qwen4exp", DEEPSEEK41_ARCH)
        shards = [f for f in entry.files if f.role in ("shard", "engram")
                  and not (omit_engram and f.is_embedding)]
        for fspec in entry.files:
            if fspec.role != "main":
                continue
            if fspec.filename == "config.json":
                _discover_safetensors(entry, search_dirs, allow_standalone_ple if omit_engram else None)
                continue
            candidates = [p for name in (*fspec.local_filenames, fspec.filename)
                          for p in by_name.get(name.lower(), [])]
            if not candidates:
                continue
            # Exclude all matched copies of this main GGUF and their expected catalog companions across search roots.
            matched_paths.update(str(p.resolve()) for p in candidates)
            for cand in candidates:
                matched_paths.update(_catalog_companion_paths(cand.parent, entry, fspec.hf_subdir))
            hit = candidates[-1]
            if shards or omit_engram:
                hit = next(
                    (p for p in reversed(candidates) if _complete_shard_set(p, [fspec, *shards])),
                    None,
                )
                if hit is None:
                    continue
            if not entry.local_path:
                entry.local_path = str(hit)
                entry.drafter_path, entry.vision_path = _gguf_sidecars(hit, entry.architecture, entry.files)
                entry.lora_path = _find_lora_sidecar(hit, entry.files)
                entry.ple_path = (
                    str(Path(allow_standalone_ple).expanduser()) if omit_engram
                    else _gguf_ple(hit, entry.architecture)
                )
                entry.size_bytes = split_shard_total_bytes(hit) + standalone_ple_bytes(hit, entry.ple_path)
        matched_paths.update(_catalog_partial_companion_paths(entry, by_name))

    # Add any other discovered local main GGUFs automatically as Tier 1 (if arch matches) or Tier 2
    for p in local_ggufs:
        rp = str(p.resolve())
        if (rp in matched_paths or is_auxiliary_gguf(p) or p.name.lower() == "ngram_bf16.gguf"
                or _QWEN4_PLE_NAME.fullmatch(p.name)):
            continue
        try:
            meta = read_gguf_meta(p)
        except Exception:
            continue
        arch = (meta.get("architecture") or "unknown").lower()
        if arch.endswith("-assistant") or arch.endswith("_assistant") or arch.endswith("_draft") or arch == "eagle3":
            continue
        if arch in ("inkling2", "inkling2_loop"):
            tier, engine, rel = 1, "inkling2", INKLING2_RELEASE
        elif is_native_universal_meta(meta):
            tier, engine, rel = 1, "b70-universal", B70_UNIVERSAL_RELEASE
        else:
            tier, engine, rel = 2, "llama-server", None
        slug = p.stem.lower().replace("_", "-")
        matched_files = _catalog_files_for_main(p)
        drafter, vision = _gguf_sidecars(p, arch, matched_files)
        lora = _find_lora_sidecar(p, matched_files)
        ple = _gguf_ple(p, arch)
        entries.append(
            ModelEntry(
                id=slug,
                name=_local_gguf_name(p, meta),
                tier=tier,
                engine=engine,
                architecture=arch,
                aliases=[p.stem, p.name],
                summary=f"Discovered local GGUF ({arch}, {meta.get('file_type_name') or 'unknown'})",
                min_b70_cards=1,
                local_path=str(p),
                drafter_path=drafter,
                vision_path=vision,
                lora_path=lora,
                ple_path=ple,
                size_bytes=split_shard_total_bytes(p) + standalone_ple_bytes(p, ple),
                release=rel,
            )
        )

    # Pin flagship inkling2 first, then native b70-universal / video engines, then Tier-2 llama-server
    def _sort_key(e: ModelEntry) -> tuple[int, int, str]:
        eng_rank = {"inkling2": 0, "b70-universal": 1, "b70-ltx25": 2, "b70-minimax-h3": 3}.get(e.engine, 4)
        return (eng_rank, 0 if e.local_path else 1, e.id)

    entries.sort(key=_sort_key)
    return entries


# config.json model_type values the native engine's HF safetensors reader accepts (engine.hpp safetensors_target_arch).
SAFETENSORS_QWEN4_TYPES = frozenset({"qwen4exp", "qwen4_exp", "qwen4_moe", "qwen4_moe_text"})


def safetensors_dir_arch(path: Path) -> str:
    """Native architecture for a local HF checkpoint directory, mirroring the engine's own identity check.

    Returns "qwen4exp" when every config section that names a model_type names a Qwen4 type, otherwise the
    first unsupported model_type (or "unknown")."""
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        return "unknown"
    recognized = False
    for section in (cfg, cfg.get("text_config")):
        if not isinstance(section, dict) or "model_type" not in section:
            continue
        mtype = section.get("model_type")
        if not isinstance(mtype, str) or mtype not in SAFETENSORS_QWEN4_TYPES:
            return str(mtype) if isinstance(mtype, str) and mtype else "unknown"
        recognized = True
    return "qwen4exp" if recognized else "unknown"


def _safetensors_dir_entry(p: Path) -> ModelEntry:
    rp = p.resolve()
    if is_dflash2_dir(rp):
        raise ValueError(
            f"{rp} is a Qwen4 DFlash-2 drafter directory (DFlash2DraftModel), not a target model; "
            f"pass it via --dflash {rp} alongside a Qwen4 target model."
        )
    shards = sorted(f for f in rp.iterdir() if f.is_file() and f.suffix.lower() == ".safetensors")
    idx_file = rp / "model.safetensors.index.json"
    if idx_file.is_file():
        try:
            idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError) as exc:
            raise ValueError(f"Cannot read {idx_file}: {exc}") from None
        weight_map = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if isinstance(weight_map, dict):
            missing = sorted({str(v) for v in weight_map.values() if isinstance(v, str) and not (rp / v).is_file()})
            if missing:
                raise ValueError(
                    f"Incomplete safetensors checkpoint {rp}: missing {len(missing)} shard(s) from "
                    f"model.safetensors.index.json (e.g. {missing[0]})"
                )
    try:
        arch = safetensors_dir_arch(rp)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(f"Cannot read {rp / 'config.json'}: {exc}") from None
    if arch != "qwen4exp":
        raise ValueError(
            f"Local safetensors checkpoint {rp} has model_type {arch!r}; the native Arcane safetensors reader "
            "serves Qwen4 checkpoints (e.g. Qwen4-35B-A3B-XeBit4). Use a GGUF for other architectures."
        )
    dir_name = rp.name or "safetensors-model"
    return ModelEntry(
        id=dir_name.lower().replace("_", "-"),
        name=dir_name,
        tier=1,
        engine="b70-universal",
        architecture=arch,
        summary=f"Local safetensors checkpoint ({arch}, {len(shards)} shard(s))",
        local_path=str(rp),
        drafter_path=next(iter(find_qwen4_dflash_dirs(rp, prefer_dblaze=True)), None),
        vision_path=str(rp / "mmproj-BF16.gguf") if (rp / "mmproj-BF16.gguf").is_file() else None,
        size_bytes=sum(f.stat().st_size for f in shards),
        release=B70_UNIVERSAL_RELEASE,
    )


def resolve_model(
    query: str,
    extra_dirs: list[str | Path] | None = None,
    *,
    allow_standalone_ple: str | None = None,
) -> ModelEntry:
    """Resolve a catalog ID, alias, local GGUF path, local safetensors checkpoint directory, or hf:org/repo:file."""
    p = Path(query).expanduser()
    if p.is_dir() and (p / "config.json").is_file() and any(
            f.is_file() and f.suffix.lower() == ".safetensors" for f in p.iterdir()):
        return _safetensors_dir_entry(p)
    if p.is_file() and p.suffix.lower() == ".gguf":
        meta = read_gguf_meta(p)
        arch = (meta.get("architecture") or "unknown").lower()
        if arch in ("inkling2", "inkling2_loop"):
            tier, engine, rel = 1, "inkling2", INKLING2_RELEASE
        elif is_native_universal_meta(meta):
            tier, engine, rel = 1, "b70-universal", B70_UNIVERSAL_RELEASE
        else:
            tier, engine, rel = 2, "llama-server", None
        matched_files = _catalog_files_for_main(p)
        drafter, vision = _gguf_sidecars(p, arch, matched_files)
        lora = _find_lora_sidecar(p, matched_files)
        standalone_ok = bool(
            allow_standalone_ple and isinstance(allow_standalone_ple, str)
            and arch in ("qwen4exp", DEEPSEEK41_ARCH)
            and Path(allow_standalone_ple).expanduser().is_file()
        )
        ple = (
            str(Path(allow_standalone_ple).expanduser())
            if standalone_ok
            else _gguf_ple(p, arch)
        )
        return ModelEntry(
            id=p.stem.lower().replace("_", "-"),
            name=_local_gguf_name(p, meta),
            tier=tier,
            engine=engine,
            architecture=arch,
            summary=f"Local GGUF ({arch})",
            min_b70_cards=1,
            local_path=str(p.resolve()),
            drafter_path=drafter,
            vision_path=vision,
            lora_path=lora,
            ple_path=ple,
            size_bytes=split_shard_total_bytes(p) + standalone_ple_bytes(p, ple),
            release=rel,
        )

    entries = (
        discover_models(extra_dirs, allow_standalone_ple=allow_standalone_ple)
        if allow_standalone_ple is not None
        else discover_models(extra_dirs)
    )
    q_low = query.strip().lower()
    for e in entries:
        if e.id.lower() == q_low or q_low in [a.lower() for a in e.aliases]:
            return e
    # Prefix / substring match if unique
    matches = [e for e in entries if q_low in e.id.lower() or q_low in e.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous model '{query}'; matches: {', '.join(m.id for m in matches)}")

    # Support hf:org/repo:filename.gguf
    if query.startswith("hf:"):
        spec = query[3:]
        if ":" not in spec:
            raise ValueError("Use hf:<org>/<repo>:<filename.gguf> to pull an arbitrary HuggingFace GGUF")
        repo, fname = spec.split(":", 1)
        return ModelEntry(
            id=Path(fname).stem.lower().replace("_", "-"),
            name=f"{repo}/{fname}",
            tier=2,
            engine="llama-server",
            architecture="unknown",
            hf_repo=repo,
            files=[ModelFileSpec(filename=fname, hf_repo=repo, role="main")],
            summary=f"HuggingFace GGUF ({repo})",
        )

    raise KeyError(f"Unknown model '{query}'. Run 'b70 list' to see available models or pass a .gguf path.")


def entry_to_dict(e: ModelEntry) -> dict[str, Any]:
    if e.engine == "inkling2":
        tlabel = "B70-Native (b70_engine / inkling2)"
    elif e.engine == "b70-universal":
        tlabel = "B70-Native (b70_engine)"
    elif e.engine == "b70-ltx25":
        tlabel = "B70-Native (arcane_ltx25)"
    elif e.engine == "b70-minimax-h3":
        tlabel = "B70-Native (arcane_minimax_h3)"
    else:
        tlabel = "Universal (llama-server)"
    return {
        "id": e.id,
        "name": e.name,
        "tier": e.tier,
        "tier_label": tlabel,
        "engine": e.engine,
        "architecture": e.architecture,
        "installed": e.local_path is not None,
        "local_path": e.local_path,
        "drafter_path": e.drafter_path,
        "vision_path": e.vision_path,
        "lora_path": e.lora_path,
        "ple_path": e.ple_path,
        "size_bytes": e.size_bytes,
        "min_b70_cards": e.min_b70_cards,
        "modality": e.modality,
        "verified_tps": e.verified_tps,
        "hf_repo": e.hf_repo,
        "summary": e.summary,
    }
