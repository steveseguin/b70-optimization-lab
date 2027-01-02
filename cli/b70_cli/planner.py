"""Two-axis preset planner (Quality x Workload), Tier-1/Tier-2 backend adapters, and opt-in ctxkeeper sidecar."""
from __future__ import annotations

import ast
import http.client
import json
import math
import mmap
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import closing
from urllib.parse import urlsplit
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from . import gguf
from .catalog import (
    B70_UNIVERSAL_ARCHS,
    B70_UNIVERSAL_LFM_ARCHS,
    B70_UNIVERSAL_TP_ARCHS,
    DEEPSEEK41_ARCH,
    DEEPSEEK41_EP_CARDS,
    DEEPSEEK41_MIN_CARDS,
    DEEPSEEK41_MAX_CARDS,
    DSPARK_SPEC_DEFAULT,
    DSPARK_SPEC_MAX,
    QWEN35_EMBEDDED_MTP_ARCHS,
    QWEN35_EMBEDDED_MTP_DEFAULT,
    ModelEntry,
    ModelFileSpec,
    _deepseek41_engine_supports,
    _deepseek41_engine_supports_multi_ep,
    _deepseek41_engine_supports_offload_flags,
    _find_sidecars,
    _gguf_tensor_info,
    _model_tokens,
    embedded_mtp_layers,
    find_dspark_drafter,
    find_dsv41_engram_ple,
    find_qwen4_dflash_dirs,
    get_model_search_dirs,
    gguf_prism_quants,
    is_qwen4_dblaze_v4_dir,
    qwen4_dflash_config_error,
    qwen4_dflash_key,
)
from .cli import validate_moe_host_gb, validate_xeh_path
from .downloader import (
    BUNDLE_UPGRADE,
    ensure_universal_runtime,
    explicit_inkling2_worker,
    find_installed_inkling2_engine,
    find_installed_universal_engine,
    inkling_native_serve_supported,
    install_inkling2_release,
    install_universal_release,
    supports_embedded_mtp,
    universal_engine_binary,
)
from .gpu_profiles import GPU_PROFILES, HARD_VRAM_RESERVE_GIB, UNKNOWN, recommend_models
from .hardware import (
    GpuInfo,
    read_mem_gib,
    WINDOWS,
    add_runtime_path,
    executable,
    process_group_options,
    build_sycl_env,
    detect_intel_gpus,
    find_ctxkeeper,
    find_llama_server,
    find_server_python,
    get_b70_home,
    get_locks_dir,
)

VALID_QUALITIES = ("lossless", "balanced", "speed")
VALID_PROFILES = ("single", "concurrent", "long-ctx")
TOOL_DIALECTS = ("auto", "chatml_qwen", "gemma4", "inkling2", "lfm3",
                 "muse_atem", "mistral_deepseek", "deepseek_dsml", "generic_json", "off")
DEEPSEEK41_CLI_MAX_SLOTS = 64
_DSV41_SWA_WINDOW = 128
_DSV41_HEAD_DIM = 512
_DSV41_COMP_ROW_HALFS = 640
_DSV41_KV_SOURCE_RATIOS = (1, 2, 2, 2)  # layers (2, 8, 14, 20); conservative ratio=1 on layer 2
_DSV41_MIRROR_RANKS = (4, 5)
_LEGACY_FLAG_ONLY_TOOL_DIALECTS = frozenset({
    "auto", "chatml_qwen", "gemma4", "inkling2", "lfm3", "mistral_deepseek", "generic_json", "off",
})
VISION_HELPER_MODES = ("auto", "ocr", "ui", "describe")
# Wave-16P: LFM2-VL (lfm2 text + clip.projector_type lfm2) attaches its mmproj to the native Lfm3Graph.
NATIVE_VISION_UNIVERSAL_ARCHS = frozenset({
    "qwen35", "qwen35moe", "qwen4exp", "gemma4", "lfm2", "lfm2moe", "lfm3", "muse-glimmer",
})


def parse_ctx_size(raw: str | int | None) -> int | None:
    """Parse human context sizes like '8k', '64k', '515k', '1m', '2m', or integer tokens."""
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw
    s = str(raw).strip().lower().replace("_", "")
    if not s:
        return None
    if s.endswith("m"):
        val = float(s[:-1])
        return int(round(val * 1048576))
    if s.endswith("k"):
        val = float(s[:-1])
        # Preserve exact 515000 shorthand as 515K if 515k, else binary KiB
        if abs(val - 515.0) < 1e-6:
            return 515000
        return int(round(val * 1024))
    return int(s)


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


@dataclass
class LaunchOptions:
    quality: str = "lossless"
    strict_quality: bool = False
    profile: str = "single"
    gpus: int | None = None          # None = auto
    cards: list[int] | None = None   # explicit card indices e.g. [0, 1]
    ctx: int | None = None
    concurrency: int = 32
    ctx_per_session: int = 8192
    host: str = "127.0.0.1"
    port: int = 8001
    use_drafter: bool = True
    use_vision: bool | str = False  # CLI and daemon opt into "auto".
    use_omni: bool = False          # Native omni towers (e.g. MiniCPM-o 5.5 vision + audio + tts + token2wav)
    max_slice_nums: int | None = None  # MiniCPM-o 5.5 vision slice cap 1..9 (None = quality-first default 9)
    ctxkeeper: bool = False
    ctxkeeper_port: int | None = None
    ctxkeeper_budget: int = 24576
    ctxkeeper_recipe: str = "agent"
    mtp: int | None = None           # Native b70_engine MTP draft depth 0..7 (None = auto)
    mtp_adaptive: bool = False       # Adaptive MTP draft depth (Wave-4A)
    mtp_tau: float | None = None     # Adaptive MTP per-step confidence threshold
    mtp_tau_cum: float | None = None # Adaptive MTP cumulative confidence threshold
    slots: int | None = None         # Native b70_engine wide-batch slot count 1..32
    replicas: int = 1                # Multi-replica DP count for b70-universal
    replica_cards: str | None = None # Explicit disjoint card groups e.g. '0;1;2;3' or '0,1;2,3'
    p2p: str | None = None           # TP>1 direct GPU P2P: None (default/env), "auto", or "off"
    mtp_weights: str | None = None   # Optional blk.40 MTP weights override path (GGUF / safetensors / HF dir)
    ple: str | None = None           # Optional standalone Engram / PLE sidecar GGUF path (--ple)
    draft: str | None = None         # Explicit external drafter GGUF (Inkling-2 DFlash-2 / Gemma-4 / Qwen3.5-3.8 MTP)
    lookup: int | None = None        # b70_engine prompt-lookup draft depth 0..7 (None = engine/env default, 0 = off)
    tool_dialect: str = "auto"
    strict_params: bool = False
    vision_helper: str | None = None
    vision_helper_card: int | None = None
    vision_helper_mode: str = "auto"
    audio_helper: str | None = None  # URL, asr[:<model>], whisper:[<server-bin>::]<model.bin>, or cmd:<template>
    video_audio: bool = False         # Transcribe video_url soundtracks via --audio-helper ([Video Audio])
    dflash: str | None = None         # Qwen4 DFlash-2 safetensors directory
    dflash_spec: int | None = None    # Maximum drafts per step (1..7)
    spec: int | None = None           # DeepSeek-V4.1 DSpark depth: None = default 5, 0 = plain target, 1..5
    tts_helper: str | None = None
    tts_helper_idle_ttl: float | None = None
    cors_origins: str | None = None
    prefix_cache_dir: str | None = None
    prefix_cache_max_bytes: int | None = None
    embed_host: bool = False
    moe_host_gb: str | None = None
    xeh: str | None = None
    prefill_borrow: bool | None = None
    kv: str | None = None             # KV override: Inkling-2 f16/q8_0; DeepSeek-V4.1 f16 or fp4 (balanced/speed)
    lora: list[str] = field(default_factory=list)  # Repeatable native GGUF LoRA PATH[:SCALE] specs (qwen35/qwen35moe)
    use_lora: bool = True  # Auto-attach catalog-declared role="lora" adapters when explicit lora is empty


def deepseek41_flags(opts: LaunchOptions) -> list[str]:
    """Use the same explicit overrides for the detached daemon and universal server."""
    flags = []
    if opts.embed_host:
        flags.append("--embed-host")
    if opts.moe_host_gb is not None:
        flags.extend(["--moe-host-gb", opts.moe_host_gb])
    if opts.xeh is not None:
        flags.extend(["--xeh", validate_xeh_path(opts.xeh)])
    if opts.prefill_borrow is not None:
        flags.append("--prefill-borrow" if opts.prefill_borrow else "--no-prefill-borrow")
    return flags


_DSPARK_STREAM_WARNING = "DSpark has changed output tokens with streamed DeepSeek 1214 experts."
_DSPARK_STREAM_DEFAULT = f"{_DSPARK_STREAM_WARNING} Using the target alone by default."


def _gpu_is_supported_arc(g: Any) -> bool:
    """Mock-safe check for an Arc B-series GPU object (real GpuInfo or test double)."""
    return bool(getattr(g, "is_b70", False) or getattr(g, "is_supported_arc", False) is True)


MAX_VRAM_CAP_MIB = 1 << 24  # 16 TiB; matches b70::kMaxVramCapMib
MAX_VRAM_CAP_RANKS = 8
_UNIVERSAL_VRAM_CAP_ENV = "B70_VRAM_CAP_MIB"
_DSV41_VRAM_CAP_ENV = "B70_DSV41_VRAM_CAP_MIB"


def _parse_vram_cap_mib(
    raw: str | None, ranks: int, env_name: str = _UNIVERSAL_VRAM_CAP_ENV,
) -> list[int] | None:
    """Strict mirror of b70::parse_vram_cap_mib (arcane/include/runtime/device.hpp).

    Unset or exactly "" means no cap (None). Non-empty values must be ASCII decimal positive
    integer MiB tokens in [1, 16777216], separated by commas with no spaces or empty tokens,
    with count 1 (replicated) or exactly `ranks` (where ranks is in [1, 8]). Index r is rank r.
    """
    if raw is None or raw == "":
        return None
    if isinstance(ranks, bool) or not isinstance(ranks, int) or not 1 <= ranks <= MAX_VRAM_CAP_RANKS:
        raise ValueError(f"{env_name}: rank count outside [1, {MAX_VRAM_CAP_RANKS}]")
    caps: list[int] = []
    for tok in raw.split(","):
        if not tok or not tok.isascii() or not tok.isdigit():
            raise ValueError(f"{env_name}: '{tok}' is not a MiB count in [1, {MAX_VRAM_CAP_MIB}]")
        value = int(tok)
        if value < 1 or value > MAX_VRAM_CAP_MIB:
            raise ValueError(f"{env_name}: '{tok}' is not a MiB count in [1, {MAX_VRAM_CAP_MIB}]")
        caps.append(value)
    if len(caps) != 1 and len(caps) != ranks:
        raise ValueError(f"{env_name}: {len(caps)} values for {ranks} ranks (give 1 or {ranks})")
    if len(caps) == 1:
        caps = caps * ranks
    return caps


def _resolve_vram_caps_mib(ranks: int, *, deepseek: bool) -> dict[str, Any]:
    """Resolve VRAM cap env vars with native precedence (resolve_dsv41_vram_caps).

    For DeepSeek-V4.1 BOTH B70_DSV41_VRAM_CAP_MIB and B70_VRAM_CAP_MIB are validated when set,
    even when the DeepSeek-specific cap wins, so a typo never falls back to an uncapped fit.
    """
    if deepseek:
        ds_caps = _parse_vram_cap_mib(
            os.environ.get(_DSV41_VRAM_CAP_ENV), ranks, _DSV41_VRAM_CAP_ENV)
        uni_caps = _parse_vram_cap_mib(
            os.environ.get(_UNIVERSAL_VRAM_CAP_ENV), ranks, _UNIVERSAL_VRAM_CAP_ENV)
        if ds_caps is not None:
            return {
                "caps": ds_caps, "env_var": _DSV41_VRAM_CAP_ENV,
                "overrides": uni_caps is not None, "from_universal": False,
            }
        return {
            "caps": uni_caps,
            "env_var": _UNIVERSAL_VRAM_CAP_ENV if uni_caps is not None else None,
            "overrides": False, "from_universal": uni_caps is not None,
        }
    uni_caps = _parse_vram_cap_mib(os.environ.get(_UNIVERSAL_VRAM_CAP_ENV), ranks, _UNIVERSAL_VRAM_CAP_ENV)
    return {
        "caps": uni_caps,
        "env_var": _UNIVERSAL_VRAM_CAP_ENV if uni_caps is not None else None,
        "overrides": False, "from_universal": uni_caps is not None,
    }


def _apply_vram_cap_budgets_gib(
    phys_total_gib: float, phys_safe_gib: float, phys_hard_gib: float, cap_mib: int | None,
) -> tuple[float, float, float]:
    """Return (eff_total_gib, eff_safe_gib, eff_hard_gib) with DeviceContext's 512 MiB reserve.

    Uncapped budgets are returned unchanged. Effective total is min(phys_total, cap/1024),
    hard budget is min(phys_hard, max(0, cap/1024 - 0.5)), and safe budget is min(phys_safe, eff_hard).
    """
    if cap_mib is None:
        return phys_total_gib, phys_safe_gib, phys_hard_gib
    cap_gib = cap_mib / 1024.0
    eff_total = min(phys_total_gib, cap_gib)
    eff_hard = min(phys_hard_gib, max(0.0, cap_gib - HARD_VRAM_RESERVE_GIB))
    eff_safe = min(phys_safe_gib, eff_hard)
    return eff_total, eff_safe, eff_hard


def _selected_rank_safe_budgets_gib(ranks: int, cards: Sequence[int] | None = None) -> list[float]:
    """Per-rank safe VRAM budgets (GiB) from the selected GPUs' profiles/capacities.

    Undetected indices (explicit --cards not in sysfs, or unit-test stand-ins) fall back to the
    B70 reference budget so offline/test estimates keep their documented baseline.
    """
    by_index: dict[int, Any] = {}
    try:
        by_index = {g.index: g for g in detect_intel_gpus()}
    except Exception:
        by_index = {}
    fallback = GPU_PROFILES["b70"].safe_vram_gib()
    budgets: list[float] = []
    ram_avail: float | None = None
    for r in range(max(0, ranks)):
        idx = cards[r] if cards is not None and r < len(cards) else r
        gpu = by_index.get(idx)
        if gpu is None:
            budgets.append(fallback)
            continue
        try:
            if gpu.profile.shared_memory:
                if ram_avail is None:
                    ram_avail = read_mem_gib()[1]
                budgets.append(float(gpu.safe_vram_gib(ram_avail)))
            else:
                budgets.append(float(gpu.safe_vram_gib(0.0)))
        except Exception:
            budgets.append(fallback)
    return budgets


def _dsv41_may_stream_1214(
    entry: ModelEntry, opts: LaunchOptions, ranks: int, weights: int | None, *,
    cards: Sequence[int] | None = None,
) -> bool:
    """Predict expert offload from the plan. The worker makes the final decision using free VRAM."""
    identity = f"{entry.id} {entry.name} {Path(entry.local_path or '').name}"
    if not re.search(r"(?<!\d)1214(?!\d)", identity):
        return False
    # Budget from the selected GPUs' own capacities (six B70s normally fit IQ2 but not Q3).
    # Honor B70_DSV41_VRAM_CAP_MIB / B70_VRAM_CAP_MIB when set so simulated smaller rigs
    # (e.g. 6x B60 on 6x B70s) predict offload and disable unsafe auto-DSpark in Lossless mode.
    raw_budgets = _selected_rank_safe_budgets_gib(ranks, cards)
    caps_mib = _resolve_vram_caps_mib(ranks, deepseek=True)["caps"]
    if caps_mib is not None:
        raw_budgets = [
            min(b, max(0.0, m / 1024.0 - HARD_VRAM_RESERVE_GIB))
            for b, m in zip(raw_budgets, caps_mib)
        ]
    budget = sum(raw_budgets) * _GIB
    cap = os.environ.get("B70_DSV41_TIER0_MAX_MIB", "").strip()
    return (ranks < DEEPSEEK41_EP_CARDS or (weights is not None and weights > budget)
            or opts.embed_host or opts.moe_host_gb is not None or cap not in ("", "0"))


def _named_dflash_dirs(model_path: str | Path | None, key: str) -> Iterator[Path]:
    """Prefer siblings, then check other installations under the configured model roots."""
    yield from map(Path, find_qwen4_dflash_dirs(
        model_path, prefer_dblaze=key == "dblaze", resolve_paths=False, include_optin_v4=key == "dblaze-v4",
    ))
    for root in get_model_search_dirs():
        yield from (cfg.parent for cfg in sorted(root.rglob("config.json")))


def _auto_qwen4_dflash(path: str | None) -> bool:
    """Apply the opt-in rule even to pre-populated catalog entries."""
    return bool(path and not is_qwen4_dblaze_v4_dir(path) and qwen4_dflash_config_error(path) is None)


def normalize_dflash_dir(
    raw: str | None,
    model_path: str | Path | None = None,
    *,
    architecture: str | None = None,
    allow_cwd_path: bool = True,
) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("--dflash requires a non-empty directory path")
    if architecture is not None and architecture.strip().lower() not in ("", "unknown", "qwen4exp"):
        raise ValueError("--dflash requires a Qwen4 (qwen4exp) target model")
    raw = raw.strip()
    key = qwen4_dflash_key(raw, allow_cwd_path=allow_cwd_path)
    if key:
        for candidate in _named_dflash_dirs(model_path, key):
            try:
                resolved = candidate.resolve()
            except (OSError, RuntimeError):
                continue
            names = (candidate.name.lower(), resolved.name.lower())
            if any("qwen38" in name or "qwen3.8" in name for name in names):
                continue
            v4 = is_qwen4_dblaze_v4_dir(candidate)
            dblaze = any("dblaze" in name for name in names)
            if key == "dblaze-v4":
                matches = v4
            elif key == "dblaze":
                matches = dblaze and not v4
            elif key == "radixark":
                matches = not v4 and not dblaze and any(
                    "radixark" in name or name == "dflash2" or ("qwen4" in name and "dflash2" in name)
                    for name in names
                )
            else:
                continue
            if matches and qwen4_dflash_config_error(candidate) is None:
                return str(resolved)
        raise FileNotFoundError(
            f"No compatible Qwen4 --dflash {key} directory found. Run 'b70 pull <model> --dflash {key}'."
        )
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"--dflash directory not found: {path}")
    reason = qwen4_dflash_config_error(path)
    if reason is not None:
        raise ValueError(f"--dflash expects a Qwen4 DFlash-2 directory: {reason}: {path}")
    return str(path.resolve())


def normalize_mtp_weights(raw: str | None) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("--mtp-weights must be a non-empty path string")
    # Keep the user's filename, including a symlink's .gguf or .safetensors suffix.
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"--mtp-weights path not found: {path}")
    if path.is_dir():
        return str(path.resolve())
    if path.is_file() and path.suffix in (".gguf", ".safetensors"):
        return str(path.parent.resolve() / path.name)
    raise ValueError(f"--mtp-weights expects a .gguf file, .safetensors file, or shard directory: {path}")


# Architectures whose native Arcane worker accepts an external MTP --draft GGUF (universal_server.py DRAFT_ARCHS).
DRAFT_UNIVERSAL_ARCHS = frozenset({"gemma4", "qwen35", "qwen35moe"})
DRAFT_MTP_MAX = 4  # Gemma-4 / Qwen3.5-3.8 MTP drafter depth (universal_server.py --mtp 0..4 with --draft)
# LFM2.5 MoE (lfm2moe) accepts an explicit opt-in DSpark --draft GGUF (--spec 1..7, one card, one slot; Issue #716).
LFM_DSPARK_ARCHS = frozenset({"lfm2moe"})
LFM_DSPARK_SPEC_MAX = 7


def normalize_draft(raw: str | None) -> str | None:
    """Return the absolute path of an explicit --draft GGUF, or None when no drafter was named."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("--draft must be a non-empty path to a drafter .gguf file")
    path = Path(raw).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"--draft drafter GGUF not found: {path}")
    if path.suffix.lower() != ".gguf":
        raise ValueError(f"--draft expects a drafter .gguf file (MTP / DFlash-2): {path}")
    # Keep the user's filename (a symlink's name carries the drafter kind) under a resolved directory.
    return str(path.parent.resolve() / path.name)


def _checked_draft(opts: LaunchOptions) -> str | None:
    draft = normalize_draft(opts.draft)
    if draft is not None and not opts.use_drafter:
        raise ValueError("--draft names a drafter but --no-drafter disables it; pass only one")
    return draft


LORA_UNIVERSAL_ARCHS = frozenset({"qwen35", "qwen35moe"})
_LORA_SCALE_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def parse_lora_spec(spec: str) -> tuple[str, float]:
    """Parse a --lora PATH[:SCALE] value; default scale is 1.0 (matches universal_server.py)."""
    if not isinstance(spec, str) or not spec:
        raise ValueError("--lora requires a non-empty PATH[:SCALE]")
    last_sep = max(spec.rfind("/"), spec.rfind("\\"))
    last_colon = spec.rfind(":")
    path = spec
    scale = 1.0
    if last_colon > last_sep:
        path = spec[:last_colon]
        scale_text = spec[last_colon + 1:]
        if not _LORA_SCALE_RE.fullmatch(scale_text):
            raise ValueError(f"Invalid --lora scale in {spec!r}; expected an ASCII decimal float")
        mantissa = scale_text.split("e", 1)[0].split("E", 1)[0]
        nonzero_text = any(ch in "123456789" for ch in mantissa)
        try:
            scale = float(scale_text)
            if not math.isfinite(scale):
                raise ValueError
            scale_f32 = struct.unpack("<f", struct.pack("<f", scale))[0]
            if not math.isfinite(scale_f32) or (nonzero_text and scale_f32 == 0.0):
                raise ValueError
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                f"Invalid --lora scale in {spec!r}; scale must be a finite float32-representable value"
            ) from exc
    if not path:
        raise ValueError(f"--lora path must not be empty in {spec!r}")
    if path.startswith("-"):
        raise ValueError(f"--lora path must not start with '-' (use ./ or an absolute path): {path!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise ValueError(f"--lora path must not contain newline or control characters: {spec!r}")
    return path, scale


def validate_lora_args(lora_specs: Sequence[str] | None) -> list[str]:
    """Validate repeatable --lora PATH[:SCALE] specs (Windows drive-letter safe)."""
    if lora_specs is None:
        return []
    if isinstance(lora_specs, (str, bytes)) or not isinstance(lora_specs, Sequence):
        raise ValueError("lora must be a list of PATH[:SCALE] strings")
    result: list[str] = []
    for spec in lora_specs:
        parse_lora_spec(spec)
        result.append(spec)
    return result


def _resolve_lora_candidate(entry: ModelEntry, spec: ModelFileSpec) -> Path | None:
    candidates: list[Path] = []
    if entry.lora_path:
        lp = Path(entry.lora_path).expanduser()
        if lp.name.lower() in {n.lower() for n in (*spec.local_filenames, spec.filename)}:
            candidates.append(lp)
    if entry.local_path:
        base = Path(entry.local_path).expanduser().parent
        folders = [base]
        if spec.hf_subdir:
            folders.append(base / spec.hf_subdir)
        for folder in folders:
            for fname in (*spec.local_filenames, spec.filename):
                candidates.append(folder / fname)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def resolve_effective_lora_specs(
    entry: ModelEntry,
    *,
    explicit_lora: Sequence[str] | None = None,
    use_lora: bool = True,
    require_exists: bool = True,
    require_explicit_exists: bool = False,
    verify_size: bool = False,
) -> list[str]:
    """Resolve effective --lora PATH[:SCALE] specs with default-on auto-attach and fail-closed errors."""
    validated_explicit = validate_lora_args(explicit_lora)
    if not use_lora:
        if validated_explicit:
            raise ValueError("--lora cannot be combined with --no-lora; pass only one")
        return []

    if validated_explicit:
        if require_explicit_exists:
            for spec_str in validated_explicit:
                path_str, _scale = parse_lora_spec(spec_str)
                p = Path(path_str).expanduser()
                if not p.is_file() or p.stat().st_size <= 0:
                    raise FileNotFoundError(
                        f"LoRA adapter file not found or empty: {path_str!r}. "
                        f"Verify the path or pass --no-lora."
                    )
        return validated_explicit

    declared = [f for f in getattr(entry, "files", ()) if f.supported and f.role == "lora"]
    if not declared:
        return []

    specs: list[str] = []
    for fspec in declared:
        cand = _resolve_lora_candidate(entry, fspec)
        if not require_exists:
            path_str = str(cand.resolve()) if cand is not None else fspec.filename
            specs.append(f"{path_str}:{float(fspec.default_scale)}")
            continue
        if cand is None or cand.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Required LoRA adapter '{fspec.filename}' for '{entry.id}' is missing or empty "
                f"(expected beside {entry.local_path or '<model>'}). "
                f"Run 'b70 pull {entry.id}' or pass --no-lora to run the base model without its adapter."
            )
        if verify_size and fspec.bytes_size and cand.stat().st_size != fspec.bytes_size:
            raise ValueError(
                f"LoRA adapter '{fspec.filename}' size mismatch for '{entry.id}': "
                f"expected {fspec.bytes_size} bytes, got {cand.stat().st_size} bytes."
            )
        specs.append(f"{cand.resolve()}:{float(fspec.default_scale)}")
    return validate_lora_args(specs)


def is_safetensors_model_dir(path: str | Path | None) -> bool:
    """A local HF checkpoint directory (config.json + *.safetensors shards), e.g. Qwen4-35B-A3B-XeBit4."""
    if not path:
        return False
    p = Path(path)
    try:
        return (p.is_dir() and (p / "config.json").is_file()
                and any(f.suffix.lower() == ".safetensors" and f.is_file() for f in p.iterdir()))
    except OSError:
        return False


def validate_mtp_weights(entry: ModelEntry, raw: str | None, *, backend: str | None = None) -> str | None:
    if raw is None:
        return None
    if backend is None:
        backend = _select_adapter(entry).name
    if backend != "b70-universal" or (entry.architecture or "").lower() != "qwen4exp":
        raise ValueError(f"--mtp-weights requires qwen4exp on b70-universal (got {entry.architecture!r} on {backend})")
    return normalize_mtp_weights(raw)


def _ple_has_engram_table(ple: Path, *, arch: str | None = None, strict: bool = False) -> bool:
    if not ple.is_file() or ple.stat().st_size <= 0:
        if strict:
            raise FileNotFoundError(f"--ple sidecar file not found or empty: {ple}")
        return False
    if ple.suffix.lower() not in (".gguf", ".gguf_file"):
        if strict:
            raise ValueError(f"--ple expects a .gguf or .gguf_file sidecar: {ple}")
        return False
    try:
        _, tensors = _gguf_tables([ple], frozenset())
        shape, _, _ = _mapped_tensor(tensors, "per_layer_token_embd.weight")
        if len(shape) != 2 or any(d <= 0 for d in shape):
            raise ValueError(
                f"--ple sidecar per_layer_token_embd.weight has shape {list(shape)}; expected 2D positive [cols, rows]"
            )
        if (arch or "").lower() == DEEPSEEK41_ARCH and shape[0] != 256:
            raise ValueError(
                f"--ple sidecar per_layer_token_embd.weight has shape {list(shape)}; expected [256, N]"
            )
        return True
    except (OSError, ValueError, KeyError, struct.error) as exc:
        if strict:
            raise ValueError(f"Invalid --ple sidecar {ple.name}: {exc}") from None
        return False


def normalize_ple(raw: str | None) -> str | None:
    """Return the resolved path of an explicit --ple Engram/PLE sidecar (.gguf or .gguf_file), or None."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("--ple must be a non-empty path to an Engram/PLE GGUF sidecar")
    path = Path(raw).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"--ple sidecar file not found: {path}")
    if path.suffix.lower() not in (".gguf", ".gguf_file"):
        raise ValueError(f"--ple expects a .gguf or .gguf_file sidecar: {path}")
    return str(path.parent.resolve() / path.name)


def validate_ple(entry: ModelEntry, raw: str | None, *, backend: str | None = None) -> str | None:
    if raw is None:
        return None
    if backend is None:
        backend = _select_adapter(entry).name
    arch = (entry.architecture or "").lower()
    if backend != "b70-universal" or arch not in ("qwen4exp", DEEPSEEK41_ARCH):
        raise ValueError(f"--ple requires qwen4exp or {DEEPSEEK41_ARCH} on b70-universal (got {entry.architecture!r} on {backend})")
    norm = normalize_ple(raw)
    _ple_has_engram_table(Path(norm), arch=arch, strict=True)
    return norm


def _validate_p2p_opt(p2p: str | None) -> str | None:
    if p2p is None:
        return None
    if p2p not in ("auto", "off"):
        raise ValueError(f"Invalid --p2p {p2p!r}; expected auto or off")
    return p2p


# Wave-16F/16H: b70_engine prompt-lookup n-gram drafting (--lookup K, verified by the unchanged target model) runs on
# the dense/MoE graph families below, one sequence per replica, with no other drafter.
PROMPT_LOOKUP_ARCHS = B70_UNIVERSAL_LFM_ARCHS | frozenset({
    "deepseek2", "glm4moelite", "llama", "qwen2", "qwen3", "qwen3moe", "phi3", "minicpm5", "muse-glimmer",
})
PROMPT_LOOKUP_MAX = 7
DEEPSEEK41_LOOKUP_MAX = 5


def _validate_lookup_opt(lookup: Any) -> None:
    if lookup is None:
        return
    if isinstance(lookup, bool) or not isinstance(lookup, int) or not 0 <= lookup <= PROMPT_LOOKUP_MAX:
        raise ValueError(f"Invalid --lookup {lookup!r}; expected an integer 0..{PROMPT_LOOKUP_MAX}")


def _engine_supports_lookup(engine_bin: Path) -> bool:
    """A non-empty b70_engine that predates Wave-16F silently ignores --lookup; look for the flag in the image.
    Missing or 0-byte stand-ins (unit tests) are treated as supporting lookup."""
    try:
        if not engine_bin.is_file() or engine_bin.stat().st_size == 0:
            return True
        with open(engine_bin, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as image:
            return image.find(b"--prompt-lookup") >= 0 or image.find(b"--lookup") >= 0
    except (OSError, ValueError):
        return False


# Hard planner policy caps for Muse Glimmer multi-slot on one Xe2 card.
# These are policy ceilings, distinct from observed worker binary / server script capabilities below.
_MUSE_MULTISLOT_MIN_SLOTS = 2
_MUSE_MULTISLOT_UNVERIFIED_SERVER_CAP = 8  # Fail closed above 8 unless the selected server confirms 9..16.
_MUSE_MULTISLOT_POLICY_CAP = 16            # Hard policy ceiling for Muse Glimmer multi-slot (Wave-P1A).

# Observed worker capability markers embedded in b70_engine usage/error strings:
# Wave-2AN embeds "2..8"; Wave-P1A embeds "2..16".
_MUSE_MULTISLOT_MARKERS = {b"--slots 2..8 and no --draft": 8, b"--slots 2..16 and no --draft": 16}
# Exact strings compiled ONLY under #ifdef B70_XE_LPG in arcane/tools/b70_engine.cpp.
# Universal Xe2 B70 binaries unconditionally contain unrelated env/device strings such as
# "B70_XE_LPG_FULL_TILES", "B70_XE_LPG_Q8_R4", and "Xe-LPG" (#745), so never match bare xe-lpg/xe_lpg.
_XE_LPG_WORKER_MARKERS = (
    b"Arcane Xe-LPG SIMD worker",
    b"muse-glimmer (text; --slots 1)",
    b"Xe-LPG worker does not support",
    b"Xe-LPG does not support --dflash or MTP",
    b"Xe-LPG gemma4 runs one sequence",
    b"B70_MUSE_GLOBAL_KV_FP4=1 is not available on Xe-LPG",
    b"No MoE, MTP or --dflash directories on Xe-LPG.",
    b"No MoE GGUFs and no speculative drafters (--draft, --dflash, --mtp, --spec) on Xe-LPG.",
)
_MUSE_SERVER_SLOTS_MSG_RE = re.compile(r"--slots\s+2\.\.(\d+)")


@dataclass(frozen=True)
class _MuseManifestCapability:
    """Manifest-declared Muse multi-slot capabilities read from manifest.json / runtime-manifest.json."""
    xe_lpg: bool = False
    worker_bool: bool | None = None
    worker_declared_cap: int | None = None   # Declared worker cap (not yet clamped to hard policy cap)
    server_bool: bool | None = None
    server_declared_cap: int | None = None   # Declared server cap (not yet clamped to hard policy cap)
    conflict: str | None = None


@dataclass(frozen=True)
class _MuseWorkerCapability:
    """Observed binary + manifest Muse multi-slot capability for the selected worker."""
    effective_cap: int                       # Confirmed ceiling after applying hard policy cap (0 = no multi-slot)
    observed_binary_cap: int | None = None   # Observed b70_engine binary marker (8 or 16)
    manifest_declared_cap: int | None = None # Manifest-declared worker cap (if any)
    xe_lpg: bool = False
    conflict: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class _MuseServerCapability:
    """Observed script + manifest Muse multi-slot capability for the selected universal_server.py."""
    effective_cap: int                       # Effective ceiling after hard policy cap & unverified-above-8 fail-closed cap
    observed_script_cap: int | None = None   # Observed validate_muse_args() AST contract ceiling (1, 2..N, or None)
    manifest_declared_cap: int | None = None # Manifest-declared server cap (if any)
    unverified_above_8: bool = False         # True when server accepts --slots but has no verified Muse >8 contract
    conflict: str | None = None
    error: str | None = None


def _muse_manifest_is_xe_lpg(manifest: dict[str, Any]) -> bool:
    caps = manifest.get("capabilities")
    sources = (manifest, caps) if isinstance(caps, dict) else (manifest,)
    for src in sources:
        if src.get("xe_lpg") is True or src.get("b70_xe_lpg") is True:
            return True
        for key in ("target", "arch_target", "backend", "profile", "platform", "variant"):
            value = src.get(key)
            if isinstance(value, str) and ("xe-lpg" in value.lower() or "xe_lpg" in value.lower()):
                return True
    return False


def _read_muse_manifest_capability(root: Path | None) -> _MuseManifestCapability:
    """Read Muse multi-slot declarations from manifest.json / runtime-manifest.json and detect contradictions."""
    if root is None:
        return _MuseManifestCapability()
    root = Path(root)
    worker_bools: set[bool] = set()
    worker_ints: set[int] = set()
    server_bools: set[bool] = set()
    server_ints: set[int] = set()
    conflicts: list[str] = []

    for name in ("manifest.json", "runtime-manifest.json"):
        mpath = root / name
        if not mpath.is_file():
            continue
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(manifest, dict):
            continue
        if _muse_manifest_is_xe_lpg(manifest):
            return _MuseManifestCapability(xe_lpg=True)
        caps = manifest.get("capabilities")
        caps = caps if isinstance(caps, dict) else {}
        server_obj = manifest.get("server")
        server_obj = server_obj if isinstance(server_obj, dict) else {}
        caps_server = caps.get("server")
        caps_server = caps_server if isinstance(caps_server, dict) else {}

        for src in (manifest, caps):
            if "muse_multislot" in src and src["muse_multislot"] is not None:
                val = src["muse_multislot"]
                if type(val) is bool:
                    worker_bools.add(val)
                else:
                    conflicts.append(f"{name}: invalid muse_multislot value {val!r}")
            for key in ("muse_max_slots", "muse_glimmer_max_slots"):
                if key in src and src[key] is not None:
                    val = src[key]
                    if type(val) is int and val >= 0:
                        worker_ints.add(val)
                    else:
                        conflicts.append(f"{name}: invalid {key} value {val!r}")
            if "muse_server_multislot" in src and src["muse_server_multislot"] is not None:
                val = src["muse_server_multislot"]
                if type(val) is bool:
                    server_bools.add(val)
                else:
                    conflicts.append(f"{name}: invalid muse_server_multislot value {val!r}")
            for key in ("muse_server_max_slots", "muse_glimmer_server_max_slots", "server_muse_max_slots"):
                if key in src and src[key] is not None:
                    val = src[key]
                    if type(val) is int and val >= 0:
                        server_ints.add(val)
                    else:
                        conflicts.append(f"{name}: invalid {key} value {val!r}")

        for src in (server_obj, caps_server):
            if "muse_multislot" in src and src["muse_multislot"] is not None:
                val = src["muse_multislot"]
                if type(val) is bool:
                    server_bools.add(val)
                else:
                    conflicts.append(f"{name}: invalid server.muse_multislot value {val!r}")
            for key in ("muse_max_slots", "muse_glimmer_max_slots"):
                if key in src and src[key] is not None:
                    val = src[key]
                    if type(val) is int and val >= 0:
                        server_ints.add(val)
                    else:
                        conflicts.append(f"{name}: invalid server.{key} value {val!r}")

    if len(worker_bools) > 1:
        conflicts.append("conflicting muse_multislot true/false declarations")
    if len(worker_ints) > 1:
        conflicts.append(f"conflicting worker Muse slot declarations {sorted(worker_ints)}")
    if len(server_bools) > 1:
        conflicts.append("conflicting server muse_multislot true/false declarations")
    if len(server_ints) > 1:
        conflicts.append(f"conflicting server Muse slot declarations {sorted(server_ints)}")

    worker_bool = next(iter(worker_bools)) if len(worker_bools) == 1 else None
    worker_int = next(iter(worker_ints)) if len(worker_ints) == 1 else None
    server_bool = next(iter(server_bools)) if len(server_bools) == 1 else None
    server_int = next(iter(server_ints)) if len(server_ints) == 1 else None

    if worker_bool is False and worker_int is not None and worker_int >= _MUSE_MULTISLOT_MIN_SLOTS:
        conflicts.append(f"muse_multislot=false conflicts with declared max slots {worker_int}")
    if worker_bool is True and worker_int is not None and worker_int < _MUSE_MULTISLOT_MIN_SLOTS:
        conflicts.append(f"muse_multislot=true conflicts with declared max slots {worker_int}")
    if server_bool is False and server_int is not None and server_int >= _MUSE_MULTISLOT_MIN_SLOTS:
        conflicts.append(f"server muse_multislot=false conflicts with declared server max slots {server_int}")
    if server_bool is True and server_int is not None and server_int < _MUSE_MULTISLOT_MIN_SLOTS:
        conflicts.append(f"server muse_multislot=true conflicts with declared server max slots {server_int}")

    return _MuseManifestCapability(
        xe_lpg=False,
        worker_bool=worker_bool,
        worker_declared_cap=worker_int,
        server_bool=server_bool,
        server_declared_cap=server_int,
        conflict="; ".join(conflicts) if conflicts else None,
    )


def _muse_worker_root(engine_root: Path, engine_bin: Path) -> Path:
    """Manifest directory corresponding to the selected worker binary (distinct on B70_UNIVERSAL_ENGINE_BIN fallback)."""
    if os.environ.get("B70_UNIVERSAL_ENGINE_BIN"):
        if engine_bin.parent.parent == engine_root or engine_bin.parent.name in ("bin", "build"):
            return engine_bin.parent.parent
        return engine_bin.parent
    return engine_root


def _muse_worker_capability(engine_bin: Path, worker_root: Path | None) -> _MuseWorkerCapability:
    """Inspect the selected b70_engine binary and its manifest for Muse multi-slot support."""
    manifest = _read_muse_manifest_capability(worker_root)
    if manifest.xe_lpg:
        return _MuseWorkerCapability(effective_cap=0, xe_lpg=True)

    observed_markers: set[int] = set()
    try:
        if engine_bin.is_file() and engine_bin.stat().st_size > 0:
            with engine_bin.open("rb") as fh:
                tail = b""
                while chunk := fh.read(1024 * 1024):
                    data = tail + chunk
                    if any(marker in data for marker in _XE_LPG_WORKER_MARKERS):
                        return _MuseWorkerCapability(effective_cap=0, xe_lpg=True)
                    for marker, slots in _MUSE_MULTISLOT_MARKERS.items():
                        if marker in data:
                            observed_markers.add(slots)
                    tail = data[-128:]
    except OSError as exc:
        return _MuseWorkerCapability(effective_cap=0, error=f"cannot inspect worker binary {engine_bin}: {exc}")

    if len(observed_markers) > 1:
        return _MuseWorkerCapability(
            effective_cap=0,
            conflict=f"worker binary {engine_bin} contains conflicting Muse slot markers {sorted(observed_markers)}",
        )
    if manifest.conflict:
        return _MuseWorkerCapability(effective_cap=0, conflict=manifest.conflict)

    observed_binary = next(iter(observed_markers), None)
    if observed_binary is not None:
        if manifest.worker_bool is False:
            return _MuseWorkerCapability(
                effective_cap=0,
                observed_binary_cap=observed_binary,
                conflict=f"manifest disables muse_multislot while worker binary advertises --slots 2..{observed_binary}",
            )
        if manifest.worker_declared_cap is not None and manifest.worker_declared_cap != observed_binary:
            return _MuseWorkerCapability(
                effective_cap=0,
                observed_binary_cap=observed_binary,
                manifest_declared_cap=manifest.worker_declared_cap,
                conflict=(
                    f"worker binary advertises --slots 2..{observed_binary} "
                    f"but manifest declares {manifest.worker_declared_cap}"
                ),
            )
        return _MuseWorkerCapability(
            effective_cap=min(observed_binary, _MUSE_MULTISLOT_POLICY_CAP),
            observed_binary_cap=observed_binary,
            manifest_declared_cap=manifest.worker_declared_cap,
        )

    # No binary marker observed (e.g. legacy or test stub binary): rely on manifest if declared.
    if manifest.worker_bool is False:
        return _MuseWorkerCapability(effective_cap=0)
    if manifest.worker_declared_cap is not None:
        if manifest.worker_declared_cap < _MUSE_MULTISLOT_MIN_SLOTS:
            return _MuseWorkerCapability(effective_cap=0, manifest_declared_cap=manifest.worker_declared_cap)
        return _MuseWorkerCapability(
            effective_cap=min(manifest.worker_declared_cap, _MUSE_MULTISLOT_POLICY_CAP),
            manifest_declared_cap=manifest.worker_declared_cap,
        )
    if manifest.worker_bool is True:
        # Boolean muse_multislot=true without an explicit integer only proves baseline Phase A (8 slots).
        return _MuseWorkerCapability(
            effective_cap=_MUSE_MULTISLOT_UNVERIFIED_SERVER_CAP,
            manifest_declared_cap=_MUSE_MULTISLOT_UNVERIFIED_SERVER_CAP,
        )
    return _MuseWorkerCapability(effective_cap=0)


def _server_supports_flag_ast(tree: ast.AST, flag: str) -> bool:
    # A worker command can mention the flag even when the server parser rejects it.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            options = {arg.value for arg in node.args
                       if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
            if flag in options:
                return True
            # argparse generates the negative spelling only for BooleanOptionalAction.
            if flag.startswith("--no-") and "--" + flag[5:] in options and any(
                kw.arg == "action" and (
                    isinstance(kw.value, ast.Attribute) and kw.value.attr == "BooleanOptionalAction"
                    or isinstance(kw.value, ast.Name) and kw.value.id == "BooleanOptionalAction"
                ) for kw in node.keywords
            ):
                return True
    return False


def _muse_server_capability(server_py: Path, server_root: Path | None) -> _MuseServerCapability:
    """Inspect the selected universal_server.py contract (validate_muse_args) and server manifest declarations.

    Generic ``--slots`` help/argument text is NOT sufficient to verify Muse >8 slots: only the known
    ``validate_muse_args`` slot-range contract or an explicit server manifest capability can confirm 9..16.
    """
    if not server_py.is_file():
        return _MuseServerCapability(effective_cap=0, error=f"missing server script {server_py}")
    try:
        tree = ast.parse(server_py.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError) as exc:
        return _MuseServerCapability(effective_cap=0, error=f"cannot inspect server script {server_py}: {exc}")

    if not _server_supports_flag_ast(tree, "--slots"):
        return _MuseServerCapability(effective_cap=1, observed_script_cap=1)

    top_ints: dict[str, int] = {}
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Constant) and type(stmt.value.value) is int):
            top_ints[stmt.targets[0].id] = stmt.value.value

    def const_int(node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return top_ints.get(node.id)
        return None

    observed_script: int | None = None
    script_conflict: str | None = None
    validate_fn = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "validate_muse_args"),
        None,
    )
    if validate_fn is not None:
        ast_bounds: set[int] = set()
        msg_bounds: set[int] = set()
        has_single_slot_guard = False
        for node in ast.walk(validate_fn):
            if isinstance(node, ast.Compare):
                if (len(node.ops) == 2 and len(node.comparators) == 2
                        and isinstance(node.comparators[0], ast.Name)
                        and node.comparators[0].id == "slots"):
                    lo = const_int(node.left)
                    hi = const_int(node.comparators[1])
                    if (isinstance(node.ops[0], ast.LtE) and isinstance(node.ops[1], ast.LtE)
                            and lo == _MUSE_MULTISLOT_MIN_SLOTS and hi is not None):
                        ast_bounds.add(hi)
                    elif (isinstance(node.ops[0], ast.GtE) and isinstance(node.ops[1], ast.GtE)
                            and hi == _MUSE_MULTISLOT_MIN_SLOTS and lo is not None):
                        ast_bounds.add(lo)
                elif (len(node.ops) == 1 and len(node.comparators) == 1
                        and isinstance(node.left, ast.Name) and node.left.id == "slots"
                        and isinstance(node.ops[0], (ast.NotEq, ast.Gt))
                        and const_int(node.comparators[0]) == 1):
                    has_single_slot_guard = True
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for m in _MUSE_SERVER_SLOTS_MSG_RE.finditer(node.value):
                    msg_bounds.add(int(m.group(1)))
                if "--slots 1" in node.value and not msg_bounds:
                    has_single_slot_guard = True

        if len(ast_bounds) > 1:
            script_conflict = f"validate_muse_args declares conflicting slot upper bounds {sorted(ast_bounds)}"
        elif ast_bounds:
            bound = next(iter(ast_bounds))
            if msg_bounds and msg_bounds != {bound}:
                script_conflict = (
                    f"validate_muse_args enforces 2..{bound} but error message advertises 2..{sorted(msg_bounds)}"
                )
            else:
                observed_script = 1 if bound < _MUSE_MULTISLOT_MIN_SLOTS else bound
        elif not msg_bounds and has_single_slot_guard:
            observed_script = 1

    if script_conflict:
        return _MuseServerCapability(effective_cap=0, conflict=script_conflict)

    manifest = _read_muse_manifest_capability(server_root)
    if manifest.conflict:
        return _MuseServerCapability(effective_cap=0, conflict=manifest.conflict)

    if observed_script is not None:
        if manifest.server_bool is False and observed_script >= _MUSE_MULTISLOT_MIN_SLOTS:
            return _MuseServerCapability(
                effective_cap=0,
                observed_script_cap=observed_script,
                conflict=(
                    f"manifest disables server muse_multislot while {server_py} "
                    f"validate_muse_args supports 1..{observed_script}"
                ),
            )
        if manifest.server_declared_cap is not None and manifest.server_declared_cap != observed_script:
            return _MuseServerCapability(
                effective_cap=0,
                observed_script_cap=observed_script,
                manifest_declared_cap=manifest.server_declared_cap,
                conflict=(
                    f"server script {server_py} validate_muse_args supports 1..{observed_script} "
                    f"but manifest declares {manifest.server_declared_cap}"
                ),
            )
        return _MuseServerCapability(
            effective_cap=min(observed_script, _MUSE_MULTISLOT_POLICY_CAP),
            observed_script_cap=observed_script,
            manifest_declared_cap=manifest.server_declared_cap,
        )

    # Server script accepts --slots but has no recognized validate_muse_args contract.
    if manifest.server_bool is False:
        return _MuseServerCapability(effective_cap=1)
    if manifest.server_declared_cap is not None:
        if manifest.server_declared_cap < _MUSE_MULTISLOT_MIN_SLOTS:
            return _MuseServerCapability(effective_cap=1, manifest_declared_cap=manifest.server_declared_cap)
        return _MuseServerCapability(
            effective_cap=min(manifest.server_declared_cap, _MUSE_MULTISLOT_POLICY_CAP),
            manifest_declared_cap=manifest.server_declared_cap,
        )
    # Fail closed above 8 on unverified/unknown server scripts: generic --slots alone never proves 9..16.
    return _MuseServerCapability(
        effective_cap=_MUSE_MULTISLOT_UNVERIFIED_SERVER_CAP,
        unverified_above_8=True,
    )


def _resolve_server_root_for_binary(engine_bin: Path, fallback: Path) -> Path:
    """Locate the matching Arcane bundle/checkout root containing serve/universal_server.py for a direct binary path."""
    resolved = engine_bin.resolve()
    candidates: list[Path] = []
    for cand in (
        engine_bin.parent.parent,
        engine_bin.parent.parent.parent,
        resolved.parent.parent,
        resolved.parent.parent.parent,
        Path(__file__).resolve().parents[2] / "arcane",
    ):
        if cand not in candidates:
            candidates.append(cand)
    for cand in candidates:
        if (cand / "serve" / "universal_server.py").is_file():
            return cand
    return fallback


def _muse_multislot_pair_capabilities(
    engine_root: Path | None,
) -> tuple[_MuseWorkerCapability, _MuseServerCapability, Path | None, Path | None]:
    """Establish Muse multi-slot capabilities on the actual selected worker + server pair without downloading."""
    if engine_root is None:
        return _MuseWorkerCapability(effective_cap=0), _MuseServerCapability(effective_cap=0), None, None
    engine_root = Path(engine_root)
    if engine_root.is_file():
        # Callers may pass an explicit worker binary path (e.g. arcane/build/b70_engine) directly.
        engine_bin = engine_root.expanduser().absolute()
        worker_root = engine_bin.parent.parent if engine_bin.parent.name in ("bin", "build") else engine_bin.parent
        server_root = _resolve_server_root_for_binary(engine_bin, worker_root)
    else:
        engine_bin = universal_engine_binary(engine_root)
        worker_root = _muse_worker_root(engine_root, engine_bin)
        server_root = engine_root
    server_py = server_root / "serve" / "universal_server.py"
    return (
        _muse_worker_capability(engine_bin, worker_root),
        _muse_server_capability(server_py, server_root),
        engine_bin,
        server_py,
    )


def _muse_multislot_limit(engine_root: Path | None) -> int:
    """Confirmed Muse --slots ceiling for the selected worker + server pair (0 when unsupported or contradictory)."""
    worker, server, _, _ = _muse_multislot_pair_capabilities(engine_root)
    if worker.xe_lpg or worker.conflict or worker.error or server.conflict or server.error:
        return 0
    if worker.effective_cap < _MUSE_MULTISLOT_MIN_SLOTS or server.effective_cap < _MUSE_MULTISLOT_MIN_SLOTS:
        return 0
    return min(worker.effective_cap, server.effective_cap, _MUSE_MULTISLOT_POLICY_CAP)


def _validate_muse_multislot_pair(engine_root: Path | None, requested_slots: int) -> None:
    """Fail before startup if the selected Muse worker or server cannot confirm requested_slots (>1)."""
    legacy_err = "Architecture 'muse-glimmer' requires --slots 1; use --replicas for concurrent requests."
    worker, server, engine_bin, server_py = _muse_multislot_pair_capabilities(engine_root)
    if engine_root is None or worker.xe_lpg:
        raise ValueError(legacy_err)
    if worker.conflict:
        raise ValueError(
            f"Contradictory Muse Glimmer worker/manifest multi-slot declarations ({worker.conflict}). "
            f"Select a matching Arcane bundle with consistent worker binary and manifest. {BUNDLE_UPGRADE}"
        )
    if worker.error:
        raise ValueError(
            f"Cannot verify Muse Glimmer worker multi-slot support ({worker.error}). "
            f"Select a matching Arcane bundle. {BUNDLE_UPGRADE}"
        )
    if worker.effective_cap < _MUSE_MULTISLOT_MIN_SLOTS:
        raise ValueError(legacy_err)
    if server.conflict:
        raise ValueError(
            f"Contradictory Muse Glimmer server/manifest multi-slot declarations ({server.conflict}). "
            f"Select a matching Arcane bundle with consistent universal_server.py and manifest. {BUNDLE_UPGRADE}"
        )
    if server.error:
        raise ValueError(
            f"Cannot verify Muse Glimmer server multi-slot support ({server.error}). "
            f"Select a matching Arcane bundle. {BUNDLE_UPGRADE}"
        )
    if server.effective_cap < _MUSE_MULTISLOT_MIN_SLOTS:
        raise ValueError(
            f"Selected Arcane server ({server_py}) only supports Muse Glimmer --slots 1 "
            f"(got {requested_slots}; worker supports 1..{worker.effective_cap}). "
            f"Select a matching Arcane bundle with both worker and universal_server.py supporting "
            f"--slots {requested_slots}, or use --replicas for concurrent requests. {BUNDLE_UPGRADE}"
        )
    # Check the tighter ceiling first so errors never overstate what the selected pair can actually run.
    if server.effective_cap < worker.effective_cap and requested_slots > server.effective_cap:
        if server.unverified_above_8:
            raise ValueError(
                f"Selected Arcane server ({server_py}) has unverified Muse Glimmer support above "
                f"--slots {server.effective_cap} (got {requested_slots}; worker supports 1..{worker.effective_cap}). "
                f"Select a matching Arcane bundle where universal_server.py confirms --slots 2..16, "
                f"or use --slots <= {server.effective_cap} / --replicas. {BUNDLE_UPGRADE}"
            )
        raise ValueError(
            f"Selected Arcane server ({server_py}) supports Muse Glimmer --slots 1..{server.effective_cap} "
            f"(got {requested_slots}; worker supports 1..{worker.effective_cap}). "
            f"Select a matching Arcane bundle with both worker and universal_server.py supporting "
            f"--slots {requested_slots}, or use --replicas for concurrent requests. {BUNDLE_UPGRADE}"
        )
    if requested_slots > worker.effective_cap:
        raise ValueError(
            f"This Muse Glimmer worker ({engine_bin}) supports --slots 1..{worker.effective_cap} "
            f"(got {requested_slots}); select a matching Arcane bundle (both worker and universal_server.py) "
            f"or use --replicas for concurrent requests. {BUNDLE_UPGRADE}"
        )
    if requested_slots > server.effective_cap:
        if server.unverified_above_8:
            raise ValueError(
                f"Selected Arcane server ({server_py}) has unverified Muse Glimmer support above "
                f"--slots {server.effective_cap} (got {requested_slots}; worker supports 1..{worker.effective_cap}). "
                f"Select a matching Arcane bundle where universal_server.py confirms --slots 2..16, "
                f"or use --slots <= {server.effective_cap} / --replicas. {BUNDLE_UPGRADE}"
            )
        raise ValueError(
            f"Selected Arcane server ({server_py}) supports Muse Glimmer --slots 1..{server.effective_cap} "
            f"(got {requested_slots}; worker supports 1..{worker.effective_cap}). "
            f"Select a matching Arcane bundle with both worker and universal_server.py supporting "
            f"--slots {requested_slots}, or use --replicas for concurrent requests. {BUNDLE_UPGRADE}"
        )


def _extract_str_choices(node: ast.AST, top_assigns: dict[str, ast.AST]) -> frozenset[str] | None:
    if isinstance(node, ast.Name) and node.id in top_assigns:
        node = top_assigns[node.id]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        vals = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        if len(vals) == len(node.elts):
            return frozenset(vals)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_str_choices(node.left, top_assigns)
        right = _extract_str_choices(node.right, top_assigns)
        if left is not None and right is not None:
            return left | right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("tuple", "list", "set", "frozenset") and len(node.args) == 1:
        return _extract_str_choices(node.args[0], top_assigns)
    return None


def _server_supported_tool_dialects_ast(tree: ast.AST) -> tuple[bool, frozenset[str] | None]:
    """Inspect universal_server.py AST for --tool-dialect flag presence and its declared choices (#684).

    Returns (flag_present, declared_choices). declared_choices is a frozenset of exact strings when
    choices= is statically resolvable on add_argument('--tool-dialect', ...), or None for a legacy
    flag-only wrapper without explicit choices.
    """
    top_assigns: dict[str, ast.AST] = {}
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        top_assigns[tgt.id] = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                top_assigns[stmt.target.id] = stmt.value
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            options = {arg.value for arg in node.args
                       if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
            if "--tool-dialect" in options:
                for kw in node.keywords:
                    if kw.arg == "choices":
                        return True, _extract_str_choices(kw.value, top_assigns)
                return True, None
    return False, None


def _server_supports_tool_dialect(server_py: Path, dialect: str) -> tuple[bool, str | None]:
    """Verify the selected universal_server.py actually supports the requested --tool-dialect value (#684)."""
    if not server_py.is_file():
        return False, f"Installed Arcane bundle does not support --tool-dialect. {BUNDLE_UPGRADE}"
    try:
        tree = ast.parse(server_py.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return False, f"Installed Arcane bundle does not support --tool-dialect. {BUNDLE_UPGRADE}"
    flag_present, choices = _server_supported_tool_dialects_ast(tree)
    if not flag_present:
        return False, f"Installed Arcane bundle does not support --tool-dialect. {BUNDLE_UPGRADE}"
    if choices is not None:
        if dialect in choices:
            return True, None
        supported = ", ".join(sorted(choices))
        return False, (
            f"Installed Arcane bundle supports --tool-dialect but does not support {dialect!r} "
            f"(supported: {supported}). {BUNDLE_UPGRADE}"
        )
    # Legacy flag-only wrapper (no explicit choices=): never claim support for newer native dialects.
    if dialect in _LEGACY_FLAG_ONLY_TOOL_DIALECTS:
        return True, None
    return False, (
        f"Installed Arcane bundle declares --tool-dialect without explicit choices and cannot be verified "
        f"for native dialect {dialect!r}. {BUNDLE_UPGRADE}"
    )


_SERVER_FLAG_CACHE: dict[tuple[str, int, int], frozenset[str]] = {}


def _server_declared_flags(server_py: Path) -> frozenset[str]:
    if not server_py.is_file():
        return frozenset()
    try:
        text = server_py.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return frozenset()
    key = (str(server_py), len(text), hash(text))
    cached = _SERVER_FLAG_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return frozenset()
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            options = {arg.value for arg in node.args
                       if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
            flags.update(options)
            if any(
                kw.arg == "action" and (
                    isinstance(kw.value, ast.Attribute) and kw.value.attr == "BooleanOptionalAction"
                    or isinstance(kw.value, ast.Name) and kw.value.id == "BooleanOptionalAction"
                ) for kw in node.keywords
            ):
                for opt in list(options):
                    if opt.startswith("--") and not opt.startswith("--no-"):
                        flags.add("--no-" + opt[2:])
    result = frozenset(flags)
    if len(_SERVER_FLAG_CACHE) > 64:
        _SERVER_FLAG_CACHE.clear()
    _SERVER_FLAG_CACHE[key] = result
    return result


def _server_supports_flag(server_py: Path, flag: str) -> bool:
    return flag in _server_declared_flags(server_py)


def _preflight_universal_bundle(
    entry: ModelEntry, engine_bin: Path, server_py: Path, *, vision: bool, video_audio: bool, draft: bool = False,
    muse_tp: bool = False, omni: bool = False,
) -> None:
    """Probe the selected bundle, which can be older than the catalog or a local build."""
    arch = entry.architecture.lower()
    engine: dict[str, tuple[bytes, ...]] = {}
    server: dict[str, str] = {}
    # Base architecture checks are shared with pull in ensure_universal_runtime.
    if arch == DEEPSEEK41_ARCH and draft:
        server["DeepSeek-V4.1 DSpark --draft"] = arch  # Wave-17J: universal_server.py DRAFT_ARCHS
    elif arch in LFM_DSPARK_ARCHS and draft:
        engine["LFM2.5 MoE DSpark --draft"] = (b"B70_LFM3_DSPARK_DRAFT",)
        server["LFM2.5 MoE DSpark --draft"] = arch  # universal_server.py DRAFT_ARCHS
    elif arch == "muse-glimmer" and draft:
        engine["Muse DFlash-2"] = (b"muse-glimmer-dflash2",)
        server["Muse DFlash-2"] = "validate_muse_args"
    elif arch == "lfm3":
        engine[arch] = (arch.encode(),)
        server[arch] = arch  # Native text-chat dispatch in universal_server.py
    elif arch in QWEN35_EMBEDDED_MTP_ARCHS and entry.local_path:
        for quant in sorted(gguf_prism_quants(Path(entry.local_path))):
            engine[quant] = (quant.encode(),)

    if vision:
        if arch in B70_UNIVERSAL_LFM_ARCHS:
            engine["LFM2-VL vision"] = (b"B70_LFM_VISION_PATH", b"lfm2 vision:")
        elif arch == "qwen4exp":
            engine["Qwen4 vision"] = (b"B70_QWEN4_VISION_PATH",)
        elif arch == "muse-glimmer":
            engine["Muse vision"] = (b"B70_MUSE_VISION_PATH",)
        # Soundtrack extraction alone is server-side. Only a native Qwen vision
        # worker uses the V command for the accompanying video frames.
        if video_audio and arch in ("qwen35", "qwen35moe", "qwen4exp"):
            engine["native video"] = (b"video=%d", b"video=1")
            server["native video"] = "_native_video_enabled"
    if muse_tp and arch == "muse-glimmer":
        engine["Muse tensor parallel"] = (b"muse-glimmer-tp",)
        server["Muse tensor parallel"] = "Muse Glimmer needs 1, 2 or 4 cards per replica"
    if omni:
        engine["MiniCPM-o audio (--audio)"] = (b"B70_QWEN35_AUDIO_PATH", b"--audio")
        engine["MiniCPM-o TTS (--tts)"] = (b"B70_QWEN35_TTS_PATH", b"--tts")
        engine["MiniCPM-o token2wav (--token2wav)"] = (b"B70_QWEN35_TOKEN2WAV_DIR", b"--token2wav")
    if not engine and not server:
        return

    try:
        # Existing wrappers declare their own capabilities. Muse DFlash-2 also
        # needs a matching server because Stage 1 already accepts --draft.
        check_server = arch == "muse-glimmer" and (draft or muse_tp)
        if engine_bin.is_file() and engine_bin.stat().st_size:
            with open(engine_bin, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as image:
                if image[:4] == b"\x7fELF" or image[:2] == b"MZ":
                    check_server = True
                    for name, markers in engine.items():
                        if not any(image.find(marker) >= 0 for marker in markers):
                            raise ValueError(f"Installed Arcane engine {engine_bin} lacks {name} support. {BUNDLE_UPGRADE}")
        if server and check_server:
            source = server_py.read_text(encoding="utf-8")
            for name, marker in server.items():
                if marker not in source:
                    raise ValueError(f"Installed Arcane server {server_py} lacks {name} support. {BUNDLE_UPGRADE}")
    except OSError as exc:
        raise ValueError(f"Cannot inspect installed Arcane bundle for {entry.id} ({exc}). {BUNDLE_UPGRADE}") from exc


def _vision_projector(entry: ModelEntry, opts: LaunchOptions, *, eligible: bool) -> Path | None:
    """Auto mode yields to a helper. Explicit vision retains each adapter's strict checks."""
    if opts.use_vision == "auto":
        if not eligible or (opts.vision_helper or "").strip():
            return None
    elif opts.use_vision is not True:
        return None
    if entry.vision_path and Path(entry.vision_path).is_file():
        return Path(entry.vision_path)
    if opts.use_vision is True:
        raise FileNotFoundError(
            f"--vision needs a vision projector (mmproj GGUF) next to the model for '{entry.id}'"
            + (f"; not found: {entry.vision_path}" if entry.vision_path else "")
            + f". Run 'b70 pull {entry.id} --vision' or place the mmproj beside the model."
        )
    return None


def _maybe_native_tokenizer_helper(engine_bin: Path, server_py: Path, tok_arg: str = "native") -> list[str]:
    """Auto-wire the zero-GPU arcane_tokenizer CPU sidecar when present beside b70_engine/arcane."""
    if tok_arg != "native":
        return []
    helper = executable(engine_bin.parent / "arcane_tokenizer")
    if not (helper.is_file() and os.access(helper, os.X_OK)):
        return []
    if not _server_supports_flag(server_py, "--native-tokenizer-helper"):
        return []
    return ["--native-tokenizer-helper", str(helper)]


# Diagnostics an engine binary carries once it implements Inkling-2 non-lossless arithmetic. Wave-15F: partial TP
# sums for --mode balanced|speed on 2/4 cards. Wave-15L: NVFP4 FP16 DPAS for --mode balanced|speed on one sequence.
# A binary without them runs Inkling-2 lossless whatever --mode says (it warns "--mode/--kv ignored").
_INK_TP_SUMS_MARKERS = (b"INK_TP_EXACT=1 keeps exact sums",)
_INK_NVFP4_DPAS_MARKERS = (b"nvfp4_dpas=", b"INK_NVFP4_DPAS_NONLOSSLESS must be 0 or 1")
_INK_WIDE_DPAS_MARKER = b"FP16 DPAS enabled for wide NVFP4 experts"  # Wave-25F
_INK_WIDE_Q8_MARKER = b"Q8_0 KV enabled for wide Inkling-2"  # Wave-25G


def inkling_engine_mode_support(engine_bin: Path) -> dict[str, bool]:
    """Which Inkling-2 non-lossless paths a bundled engine binary implements."""
    found = {"tp": False, "one_card": False, "wide": False, "wide_q8": False}
    try:
        with open(engine_bin, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as image:
            found["tp"] = any(image.find(m) >= 0 for m in _INK_TP_SUMS_MARKERS)
            found["one_card"] = any(image.find(m) >= 0 for m in _INK_NVFP4_DPAS_MARKERS)
            found["wide"] = image.find(_INK_WIDE_DPAS_MARKER) >= 0
            found["wide_q8"] = image.find(_INK_WIDE_Q8_MARKER) >= 0
    except (OSError, ValueError):  # unreadable, or empty (mmap of 0 bytes)
        pass
    return found


# Wave-17H..18G b70_engine binaries refuse DeepSeek-V4.1 --mode balanced with this message; Wave-18H Track A engines
# run deepseek41 balanced (XMX dense prefill, FP16 KV) and no longer carry it.
_DSV41_LOSSLESS_ONLY_MARKER = b"deepseek41 requires lossless FP16 KV"
_DSV41_NO_SPEED_MARKER = b"deepseek41 supports --mode lossless or --mode balanced only"


def deepseek41_engine_supports_balanced(engine_bin: Path) -> bool:
    return _deepseek41_engine_supports(engine_bin, _DSV41_LOSSLESS_ONLY_MARKER)


def deepseek41_engine_supports_speed(engine_bin: Path) -> bool:
    return _deepseek41_engine_supports(engine_bin, _DSV41_LOSSLESS_ONLY_MARKER, _DSV41_NO_SPEED_MARKER)


def _deepseek41_engine_supports_lookup(engine_bin: Path) -> bool:
    # Older engines accept --lookup on other architectures only.
    return _deepseek41_engine_supports(engine_bin, required=b"0..5 on deepseek41")


def _deepseek41_server_supports_lookup(server_py: Path) -> bool:
    """Wave-21X+ universal_server.py defines DEEPSEEK41_LOOKUP_MAX >= 1; older bundles accept --lookup only on Dense/LFM/MLA."""
    try:
        tree = ast.parse(server_py.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEEPSEEK41_LOOKUP_MAX"
                                                    for t in node.targets):
                val = ast.literal_eval(node.value)
                return type(val) is int and val >= 1
    except (OSError, SyntaxError, ValueError, TypeError):
        return False
    return False


def _deepseek41_server_supports_speed(server_py: Path) -> bool:
    """Some bundles accept --mode speed generally but restrict DeepSeek in resolve_mode_kv."""
    try:
        tree = ast.parse(server_py.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEEPSEEK41_MODES"
                                                    for t in node.targets):
                return "speed" in ast.literal_eval(node.value)
    except (OSError, SyntaxError, ValueError, TypeError):
        return False
    return True


def _deepseek41_engine_supports_fp4(engine_bin: Path) -> bool:
    return _deepseek41_engine_supports(engine_bin, required=b"deepseek41 --kv fp4")


def _deepseek41_server_supports_fp4(server_py: Path) -> bool:
    try:
        if server_py.stat().st_size == 0:
            return True
        return "deepseek41 --kv fp4" in server_py.read_text(encoding="utf-8")
    except OSError:
        return False


def _read_deepseek41_manifest_max_slots(engine_dir: Path | None) -> tuple[int | None, int | None]:
    """Optional explicit DeepSeek-V4.1 multi-slot caps from manifest.json (can only tighten, never inflate)."""
    if engine_dir is None:
        return None, None
    manifest_path = Path(engine_dir) / "manifest.json"
    if not manifest_path.is_file():
        return None, None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    backends = data.get("backends")
    uni = backends.get("arcane-universal") if isinstance(backends, dict) else None
    sources = [s for s in (uni, data) if isinstance(s, dict)]

    def pick_int(*keys: str) -> int | None:
        for src in sources:
            for key in keys:
                if key in src:
                    val = src[key]
                    if type(val) is int and val >= 1:
                        return val
                    return 1  # invalid/false declaration fails closed
        return None

    shared = pick_int("deepseek41_max_slots")
    worker_cap = pick_int("worker_deepseek41_max_slots", "engine_deepseek41_max_slots")
    server_cap = pick_int("server_deepseek41_max_slots")
    if shared is not None:
        worker_cap = shared if worker_cap is None else min(worker_cap, shared)
        server_cap = shared if server_cap is None else min(server_cap, shared)
    return worker_cap, server_cap


def _deepseek41_engine_max_slots(engine_bin: Path, engine_dir: Path | None = None) -> int:
    """Probe the selected engine binary for native DeepSeek-V4.1 multi-slot support (fail closed to 1).

    Never infers native support from manifest.json or universal_server.py alone: binary markers are required,
    while manifest.json can only tighten the cap.
    """
    try:
        if not engine_bin.is_file() or engine_bin.stat().st_size == 0:
            return 1
        with open(engine_bin, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as image:
            has_w64 = image.find(b"B70_DSV41_WIDE64") >= 0
            has_w32 = (
                has_w64
                or image.find(b"DeepSeek41: --slots must be in") >= 0
                or image.find(b"deepseek41 supports --slots") >= 0
            )
    except (OSError, ValueError):
        return 1
    bin_cap = DEEPSEEK41_CLI_MAX_SLOTS if has_w64 else (32 if has_w32 else 1)
    manifest_worker, _ = _read_deepseek41_manifest_max_slots(engine_dir)
    if manifest_worker is not None:
        return min(bin_cap, manifest_worker)
    return bin_cap


def _deepseek41_server_max_slots(server_py: Path, engine_dir: Path | None = None) -> int:
    """Inspect the selected universal_server.py AST for DeepSeek-V4.1 multi-slot support (fail closed to 1)."""
    if not server_py.is_file():
        return 1
    try:
        source = server_py.read_text(encoding="utf-8")
        if not source.strip():
            return 1
        tree = ast.parse(source)
    except (OSError, SyntaxError, UnicodeError):
        return 1
    if not _server_supports_flag_ast(tree, "--slots"):
        return 1
    has_validator = any(
        isinstance(n, ast.FunctionDef) and n.name == "validate_deepseek41_args" for n in ast.walk(tree)
    )
    if not has_validator:
        return 1
    declared: int | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            val_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
            val_node = stmt.value
        else:
            continue
        for tgt in targets:
            if isinstance(tgt, ast.Name) and tgt.id == "DEEPSEEK41_MAX_SLOTS":
                if isinstance(val_node, ast.Constant) and type(val_node.value) is int:
                    declared = val_node.value
    if declared is None or declared < 2:
        return 1
    srv_cap = declared
    if srv_cap > 32 and "B70_DSV41_WIDE64" not in source:
        srv_cap = 32
    _, manifest_server = _read_deepseek41_manifest_max_slots(engine_dir)
    if manifest_server is not None:
        srv_cap = min(srv_cap, manifest_server)
    return max(1, srv_cap)


def _dsv41_fp4_slab_bytes(rows: int) -> int:
    """Exact Fp4SlabLayout(rows).total_bytes from xe2_dsv41_kv_fp4.hpp."""
    def align64(x: int) -> int:
        return (x + 63) & ~63
    comp_scale_off = align64(rows * 256)
    idx_data_off = align64(comp_scale_off + rows * 32)
    idx_scale_off = align64(idx_data_off + rows * 64)
    return idx_scale_off + rows * 4


def _dsv41_source_cache_bytes(ctx: int, ratio: int, kv: str) -> int:
    rows = (ctx + ratio - 1) // ratio
    row_bytes = _dsv41_fp4_slab_bytes(rows) if kv == "fp4" else rows * _DSV41_COMP_ROW_HALFS * 2
    pending = 2 * _DSV41_HEAD_DIM * 4 if ratio == 2 else 0
    return row_bytes + pending


def _dsv41_wide_kv_rank_bytes(ctx: int, slots: int, kv: str, n_ranks: int) -> list[int]:
    """Per-rank DeepSeek-V4.1 KV cache bytes (SWA rings + compressed KV sources + source-20 mirror) for `slots`."""
    ring_bytes = _DSV41_SWA_WINDOW * _DSV41_HEAD_DIM * 2
    if n_ranks == DEEPSEEK41_EP_CARDS:
        per_slot = [0] * DEEPSEEK41_EP_CARDS
        source_ratio = dict(zip(_DSV41_KV_SOURCES, _DSV41_KV_SOURCE_RATIOS))
        for il, owner in enumerate(_DSV41_BLOCK_OWNER):
            per_slot[owner] += ring_bytes
            if il in source_ratio:
                per_slot[owner] += _dsv41_source_cache_bytes(ctx, source_ratio[il], kv)
        mirror_bytes = _dsv41_source_cache_bytes(ctx, source_ratio[20], kv)
        for r in _DSV41_MIRROR_RANKS:
            per_slot[r] += mirror_bytes
        return [b * slots for b in per_slot]
    # Non-EP6 topologies: conservative per-rank lower bound covering owned rings + at least one KV source.
    blocks_per_rank = (40 + max(1, n_ranks) - 1) // max(1, n_ranks)
    src_bytes = _dsv41_source_cache_bytes(ctx, 1, kv)
    per_slot_worst = blocks_per_rank * ring_bytes + src_bytes
    return [per_slot_worst * slots for _ in range(max(1, n_ranks))]


def _selected_rank_hard_budgets_gib(ranks: int, cards: Sequence[int] | None = None) -> list[float]:
    """Per-rank hard VRAM budgets (GiB) honoring B70_DSV41_VRAM_CAP_MIB / B70_VRAM_CAP_MIB."""
    by_index: dict[int, Any] = {}
    try:
        by_index = {g.index: g for g in detect_intel_gpus()}
    except Exception:
        by_index = {}
    fallback = GPU_PROFILES["b70"].hard_vram_gib()
    budgets: list[float] = []
    ram_avail: float | None = None
    for r in range(max(0, ranks)):
        idx = cards[r] if cards is not None and r < len(cards) else r
        gpu = by_index.get(idx)
        if gpu is None:
            budgets.append(fallback)
            continue
        try:
            if gpu.profile.shared_memory:
                if ram_avail is None:
                    ram_avail = read_mem_gib()[1]
                budgets.append(float(gpu.hard_vram_gib(ram_avail)))
            else:
                budgets.append(float(gpu.hard_vram_gib(0.0)))
        except Exception:
            budgets.append(fallback)
    caps_mib = _resolve_vram_caps_mib(ranks, deepseek=True)["caps"]
    if caps_mib is not None:
        budgets = [
            min(b, max(0.0, m / 1024.0 - HARD_VRAM_RESERVE_GIB))
            for b, m in zip(budgets, caps_mib)
        ]
    return budgets


def _check_dsv41_multislot_vram_budget(
    entry: ModelEntry, opts: LaunchOptions, cards: list[int], eff_ctx: int, eff_slots: int, kv_value: str,
    weights: int | None, weight_shards: list[Path],
) -> None:
    """Fail cleanly before model load when requested multi-slot DeepSeek KV (+ resident weights) exceeds per-rank VRAM."""
    n = len(cards)
    hard_gib = _selected_rank_hard_budgets_gib(n, cards)
    kv_ranks = _dsv41_wide_kv_rank_bytes(eff_ctx, eff_slots, kv_value, n)
    offload_active = (
        n < DEEPSEEK41_EP_CARDS or opts.embed_host or opts.moe_host_gb is not None
        or os.environ.get("B70_DSV41_TIER0_MAX_MIB", "").strip() not in ("", "0")
    )
    weight_ranks = [0] * n
    if n == DEEPSEEK41_EP_CARDS and not offload_active:
        parsed_ranks: list[int] | None = None
        if weight_shards:
            try:
                parsed_ranks = _dsv41_target_rank_bytes(weight_shards)
            except (OSError, ValueError, KeyError, struct.error):
                parsed_ranks = None
        if parsed_ranks is not None:
            weight_ranks = parsed_ranks
        elif weights:
            per_rank_w = (weights + n - 1) // n
            weight_ranks = [per_rank_w] * n
    needed = [w + k for w, k in zip(weight_ranks, kv_ranks)]
    hard_bytes = [int(b * _GIB) for b in hard_gib]
    worst = max(range(n), key=lambda r: (needed[r] - hard_bytes[r], needed[r], r))
    if needed[worst] > hard_bytes[worst]:
        kv_hint = (
            " or pass --kv fp4 with --quality balanced|speed"
            if kv_value != "fp4" else ""
        )
        raise ValueError(
            f"DeepSeek-V4.1-Flash (deepseek41) --slots {eff_slots} at --ctx {eff_ctx} (--kv {kv_value}) exceeds "
            f"per-rank VRAM budget on rank {worst} (card {cards[worst]}): estimated "
            f"{needed[worst] / _GIB:.2f} GiB (weights {weight_ranks[worst] / _GIB:.2f} GiB + "
            f"KV {kv_ranks[worst] / _GIB:.2f} GiB) > {hard_gib[worst]:.2f} GiB hard per-rank budget. "
            f"Reduce --slots or --ctx{kv_hint}."
        )


def _deepseek41_server_supports_ep(server_py: Path, ep_cards: int) -> bool:
    """Read the wrapper's declared EP limits without importing or running it."""
    try:
        tree = ast.parse(server_py.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return False

    limits: dict[str, int] = {}
    ep_range = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        value = node.value
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id in ("DEEPSEEK41_MAX_CARDS", "DEEPSEEK41_EP_CARDS"):
                if isinstance(value, ast.Constant) and type(value.value) is int:
                    limits[target.id] = value.value
            elif target.id == "DEEPSEEK41_EP_RANGE" and isinstance(value, ast.Tuple) and len(value.elts) == 2:
                ep_range = value.elts

    def bound(expr: ast.expr) -> int | None:
        if isinstance(expr, ast.Name):
            return limits.get(expr.id)
        if isinstance(expr, ast.Constant) and type(expr.value) is int:
            return expr.value
        return None

    if ep_range is not None:
        lo, hi = map(bound, ep_range)
        if lo is not None and hi is not None:
            return lo <= ep_cards <= hi
    if "DEEPSEEK41_MAX_CARDS" in limits:
        return 1 <= ep_cards <= limits["DEEPSEEK41_MAX_CARDS"]
    # Archived wrappers declared only the exact EP size. Minimal wrappers may declare neither.
    if "DEEPSEEK41_EP_CARDS" in limits:
        return ep_cards == limits["DEEPSEEK41_EP_CARDS"]
    return True


def _manifest_declares_inkling_quality(manifest: dict[str, Any], quality: str) -> bool:
    if not isinstance(manifest, dict):
        return False
    backends = manifest.get("backends")
    ink = backends.get("inkling2") if isinstance(backends, dict) else None
    ink_qualities = ink.get("qualities") if isinstance(ink, dict) else None
    if isinstance(ink_qualities, dict):
        info = ink_qualities.get(quality)
        if isinstance(info, dict) and "supported" in info:
            return info.get("supported") is True
    top_qualities = manifest.get("qualities")
    if isinstance(top_qualities, dict):
        info = top_qualities.get(quality)
        if isinstance(info, dict) and info.get("supported") is True:
            return True
    return False


_C_ATOI = re.compile(r"[ \t\n\v\f\r]*([+-]?[0-9]+)")


def _c_atoi(value: str) -> int:
    """std::atoi as the native launcher applies it (shared/platform.hpp env_flag): leading C whitespace, an optional
    sign, then decimal digits; anything else reads as 0. So INK_TP_EXACT=01 is nonzero (exact sums)."""
    match = _C_ATOI.match(value)
    return int(match[1]) if match else 0


def _inkling_native_tp_env(n_cards: int, lossless: bool) -> tuple[bool, str | None]:
    """The native one-sequence TP startup decision for this environment, mirrored from
    experiments/own-xpu-runtime/shared/tp_p2p_ink_host.hpp (resolve_sum_plan, sum_mode_error, placement_for).

    Returns (partial TP sums, the reason native startup refuses the run or None)."""
    exact = os.environ.get("INK_TP_EXACT")
    place = os.environ.get("INK_TP_PLACE") or "1"
    replicated = os.environ.get("INK_TP_REPLICATED") == "1"
    if exact:   # an explicit INK_TP_EXACT is honoured verbatim, whatever the mode
        partial = not replicated and _c_atoi(exact) == 0
    else:       # automatic: non-lossless on 2/4 sharded cards with a placement partial sums admit
        partial = n_cards in (2, 4) and not lossless and not replicated and place in ("0", "1")
    if partial and lossless:
        return partial, (f"INK_TP_EXACT={exact} (partial TP sums, can change tokens) is lossy and cannot run "
                         "--mode lossless; unset INK_TP_EXACT")
    if replicated or place in ("0", "1"):   # a replicated trunk loads no expert placement
        return partial, None
    if partial:
        return partial, f"INK_TP_PLACE={place} needs exact sums (INK_TP_EXACT=1), but partial sums were selected"
    if place == "2" and n_cards not in (2, 4):
        return partial, (f"INK_TP_PLACE=2: the built-in table with shared experts is for TP = 2 or 4 only; use "
                         f"INK_TP_PLACE=1 or 0, or give a TP = {n_cards} table file")
    return partial, None


@dataclass(frozen=True)
class _InklingMode:
    quality: str
    warning: str | None = None
    wide_q8: bool = False
    wide_dpas: bool = False


def _negotiate_inkling_native_quality(
    opts: "LaunchOptions", manifest: dict[str, Any], engine_bin: Path, *, wide: bool, n_cards: int,
) -> _InklingMode:
    """Effective --mode for native Inkling-2 (universal_server.py) and an honest warning when it falls back.

    wide: the engine decodes more than one slot (the native wide worker); n_cards: the cards of one engine
    (a TP group; 1 for each one-card concurrent replica). Environments native startup would refuse raise."""
    quality = opts.quality
    dpas = os.environ.get("INK_NVFP4_DPAS_NONLOSSLESS")
    if dpas not in (None, "", "0", "1"):
        raise ValueError("INK_NVFP4_DPAS_NONLOSSLESS must be 0 or 1 (native Inkling-2 startup refuses other values).")
    tp = n_cards > 1 and not wide
    partial = False
    if tp:
        partial, refusal = _inkling_native_tp_env(n_cards, quality == "lossless")
        if refusal:
            raise ValueError(f"Engine 'inkling2' cannot start TP={n_cards}: {refusal}.")
    if quality == "lossless":
        if dpas == "1":
            raise ValueError("INK_NVFP4_DPAS_NONLOSSLESS=1 changes NVFP4 arithmetic and requires --quality balanced "
                             "or speed; unset it for lossless.")
        return _InklingMode(quality)
    exact = os.environ.get("INK_TP_EXACT")
    # Earlier bundles can advertise both qualities for single-sequence workers only.
    support = inkling_engine_mode_support(engine_bin) if wide else {}
    wide_q8 = wide and support["wide_q8"] and opts.kv != "f16"
    if opts.kv == "q8_0" and not wide_q8:
        raise ValueError("--kv q8_0 requires a Wave-25G+ Inkling-2 wide worker (--slots > 1)")
    if wide and not support["wide"]:
        reason = "native Inkling-2 wide decoding (--slots > 1) has no non-lossless path"
    elif tp and os.environ.get("INK_TP_REPLICATED") == "1":
        reason = "INK_TP_REPLICATED=1 disables sharded partial TP sums"
    elif tp and not partial and exact:
        reason = f"INK_TP_EXACT={exact} keeps exact TP sums and prevents TP NVFP4 DPAS"
    elif tp and not partial and n_cards not in (2, 4):
        reason = f"automatic partial TP sums run on 2 or 4 cards, not {n_cards}"
    elif tp and not partial:
        reason = "the requested INK_TP_PLACE needs exact TP sums and prevents TP NVFP4 DPAS"
    elif not tp and dpas == "0":
        reason = "INK_NVFP4_DPAS_NONLOSSLESS=0 disables one-card non-lossless NVFP4 DPAS"
    elif not tp and os.environ.get("B70_INKLING_NV_COMPACT") == "0":
        reason = "B70_INKLING_NV_COMPACT=0 disables the compact NVFP4 path required by one-card DPAS"
    elif wide and opts.ctx_per_session < 2:
        reason = "native Inkling-2 wide decoding requires at least 2 context positions for NVFP4 DPAS"
    elif wide:
        return _InklingMode(quality, wide_q8=wide_q8, wide_dpas=True)
    else:
        need = "tp" if tp else "one_card"
        if _manifest_declares_inkling_quality(manifest, quality) or inkling_engine_mode_support(engine_bin)[need]:
            return _InklingMode(quality)
        reason = (
            f"the bundled engine ({engine_bin.name}) predates Inkling-2 --mode {quality} on "
            + ("TP=%d (Wave-15F partial TP sums)" % n_cards if tp else "one card (Wave-15L NVFP4 DPAS)")
        )
    # Q8 KV can run independently even if the compact NVFP4 DPAS path is disabled.
    if wide_q8:
        return _InklingMode(quality, wide_q8=True)
    if opts.strict_quality:
        raise ValueError(f"Engine 'inkling2' cannot run --quality {quality}: {reason} (--strict-quality set).")
    if dpas == "1":
        # The native worker refuses this override with --mode lossless. Do not
        # quietly change a user's environment or emit a plan that cannot start.
        raise ValueError(f"Engine 'inkling2' cannot run --quality {quality}: {reason}; "
                         "unset INK_NVFP4_DPAS_NONLOSSLESS to allow lossless fallback.")
    if tp:
        _, refusal = _inkling_native_tp_env(n_cards, True)
        if refusal:   # the lossless fallback must itself start
            raise ValueError(f"Engine 'inkling2' cannot run --quality {quality} ({reason}) nor its lossless "
                             f"fallback on TP={n_cards}: {refusal}.")
    return _InklingMode("lossless", f"inkling2: {reason}; falling back honestly to 'lossless' (FP16 KV).")


def preflight_mtp_weights_bundle(entry: ModelEntry, engine_dir: Path | None = None) -> None:
    """Require an explicit server transport; older native workers may ignore the env var."""
    if engine_dir is None:
        engine_dir = find_installed_universal_engine() or install_universal_release(entry.release)
    if not _server_supports_flag(engine_dir / "serve" / "universal_server.py", "--mtp-weights"):
        raise ValueError(
            f"Installed Arcane bundle at {engine_dir} does not support --mtp-weights; "
            "select an override-capable bundle or omit --mtp-weights."
        )


def _universal_bundle(entry: ModelEntry, opts: LaunchOptions) -> Path:
    return ensure_universal_runtime(
        entry, find_installed_universal_engine(), embedded_mtp=bool(opts.mtp and not opts.draft),
    )


def _inkling_bundle(entry: ModelEntry) -> tuple[Path, Path | None, bool]:
    """Resolve the bundle root, unified worker (if any), and native serving capability together."""
    worker = explicit_inkling2_worker(entry.architecture)
    if worker is not None:
        return worker.parent.parent, worker, True
    root = find_installed_inkling2_engine() or install_inkling2_release(entry.release)
    unified = next(
        (b for name in ("b70_engine", "arcane") if (b := executable(root / "bin" / name)).is_file()), None
    )
    return root, unified, unified is not None and inkling_native_serve_supported(root)


def _is_minicpmo55_entry(entry: ModelEntry) -> bool:
    """Identify MiniCPM-o 5.5 (4-tower Qwen3.5-MoE omni stack, 16-bit KV default in Balanced)."""
    arch_low = str(getattr(entry, "architecture", "") or "").lower()
    if arch_low == "minicpmo55":
        return True
    if getattr(entry, "modality", "") == "omni" and arch_low in ("qwen35", "qwen35moe"):
        return True
    for raw in (
        getattr(entry, "id", "") or "",
        getattr(entry, "name", "") or "",
        getattr(entry, "local_path", "") or "",
        getattr(entry, "vision_path", "") or "",
    ):
        low = str(raw).lower()
        if "minicpm-o" in low or "minicpmo" in low:
            return True
    return False


def _minicpmo55_omni_sidecars(entry: ModelEntry) -> dict[str, Path | None]:
    """Locate canonical MiniCPM-o 5.5 omni tower files (audio, tts, tts_projector, token2wav dir) on Linux & Windows."""
    out: dict[str, Path | None] = {"audio": None, "tts": None, "tts_projector": None, "token2wav": None}
    if not entry.local_path:
        return out
    model_dir = Path(entry.local_path).expanduser().resolve().parent
    files = list(getattr(entry, "files", None) or ())

    def _find_exact_role_file(
        role: str,
        canonical_names: tuple[str, ...],
        fallback_subdir: str,
        *,
        exclude_substrings: tuple[str, ...] = (),
        require_substrings: tuple[str, ...] = (),
    ) -> Path | None:
        matched_specs = []
        for spec in files:
            if spec.role != role:
                continue
            low = spec.filename.lower()
            if exclude_substrings and any(sub in low for sub in exclude_substrings):
                continue
            if require_substrings and not all(sub in low for sub in require_substrings):
                continue
            matched_specs.append(spec)
        for spec in matched_specs:
            for cand in (
                (model_dir / spec.hf_subdir / spec.filename) if spec.hf_subdir else None,
                model_dir / spec.filename,
            ):
                if cand is not None and cand.is_file():
                    return cand.resolve()
        for name in canonical_names:
            for cand in (model_dir / fallback_subdir / name, model_dir / name):
                if cand.is_file():
                    return cand.resolve()
        return None

    out["audio"] = _find_exact_role_file(
        "audio", ("MiniCPM-o-5_5-audio-F16.gguf",), "audio", exclude_substrings=("projector",),
    )
    out["tts"] = _find_exact_role_file(
        "tts", ("MiniCPM-o-5_5-tts-F16.gguf",), "tts", exclude_substrings=("projector",),
    )
    out["tts_projector"] = _find_exact_role_file(
        "tts", ("MiniCPM-o-5_5-projector-F16.gguf",), "tts", require_substrings=("projector",),
    )

    t2w_required = ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf")
    for cand_dir in (model_dir / "token2wav-gguf", model_dir):
        if cand_dir.is_dir() and all((cand_dir / fname).is_file() for fname in t2w_required):
            out["token2wav"] = cand_dir.resolve()
            break
    return out


def serving_flags(entry: ModelEntry, opts: LaunchOptions) -> list[str]:
    is_minicpmo55 = _is_minicpmo55_entry(entry)
    if opts.kv is not None:
        if entry.architecture.lower() == DEEPSEEK41_ARCH:
            if opts.kv not in ("f16", "fp4"):
                raise ValueError("--kv for deepseek41 must be f16 or fp4 (--kv q8_0 is not supported; fp4 requires balanced/speed)")
        elif entry.architecture.lower() == "muse-glimmer":
            if opts.kv not in ("f16", "q8", "q8_0"):
                raise ValueError("--kv for muse-glimmer must be f16 or q8_0")
            if opts.kv in ("q8", "q8_0") and opts.quality == "lossless":
                raise ValueError("muse-glimmer --kv q8_0 is not supported with lossless quality (use --quality balanced or --kv f16)")
        elif is_minicpmo55:
            if opts.kv not in ("f16", "q8", "q8_0"):
                raise ValueError("--kv for minicpm-o-5.5 must be f16 or q8_0")
            if opts.kv in ("q8", "q8_0") and opts.quality == "lossless":
                raise ValueError("minicpm-o-5.5 --kv q8_0 is not supported with lossless quality (use --quality balanced or --kv f16)")
        elif _select_adapter(entry).name != "inkling2":
            raise ValueError("--kv overrides are supported for Inkling-2 only")
    if type(opts.use_omni) is not bool:
        raise ValueError("Invalid use_omni setting")
    if opts.use_omni:
        if not is_minicpmo55 and getattr(entry, "modality", "") != "omni":
            raise ValueError(f"--omni requires a native omni model (e.g. minicpm-o-5.5); got '{entry.id}'")
        if opts.use_vision is False:
            raise ValueError("--omni cannot be combined with --no-vision")
    if opts.max_slice_nums is not None:
        if type(opts.max_slice_nums) is not int or not 1 <= opts.max_slice_nums <= 9:
            raise ValueError(f"--max-slice-nums must be an integer from 1 to 9 (got {opts.max_slice_nums!r})")
        if not is_minicpmo55:
            raise ValueError(f"--max-slice-nums is supported for MiniCPM-o 5.5 only (got '{entry.id}')")
    if (opts.embed_host or opts.moe_host_gb is not None) and entry.architecture.lower() != DEEPSEEK41_ARCH:
        raise ValueError("--embed-host / --moe-host-gb are supported for deepseek41 only")
    if (opts.xeh is not None or opts.prefill_borrow is not None) and entry.architecture.lower() != DEEPSEEK41_ARCH:
        raise ValueError("--xeh / --prefill-borrow are supported for deepseek41 only")
    if opts.tool_dialect not in TOOL_DIALECTS or type(opts.strict_params) is not bool:
        raise ValueError("Invalid tool dialect or strict_params setting")
    if opts.vision_helper_mode not in VISION_HELPER_MODES:
        raise ValueError(f"Invalid --vision-helper-mode {opts.vision_helper_mode!r}; expected one of: {', '.join(VISION_HELPER_MODES)}")
    if opts.vision_helper_card is not None and (type(opts.vision_helper_card) is not int or opts.vision_helper_card < 0):
        raise ValueError(f"Invalid --vision-helper-card {opts.vision_helper_card!r}; expected a non-negative card index")
    flags = [] if opts.tool_dialect == "auto" else ["--tool-dialect", opts.tool_dialect]
    check_flags = [] if opts.tool_dialect == "auto" else ["--tool-dialect"]
    if opts.strict_params:
        flags.append("--strict-params")
        check_flags.append("--strict-params")
    vhelper = (opts.vision_helper or "").strip()
    if opts.vision_helper is not None and not vhelper:
        raise ValueError("--vision-helper must be a non-empty URL or model spec")
    if vhelper:
        flags.extend(["--vision-helper", vhelper])
        check_flags.append("--vision-helper")
    if opts.vision_helper_card is not None:
        if not vhelper:
            raise ValueError("--vision-helper-card requires --vision-helper")
        flags.extend(["--vision-helper-card", str(opts.vision_helper_card)])
        check_flags.append("--vision-helper-card")
    if opts.vision_helper_mode != "auto":
        if not vhelper:
            raise ValueError("--vision-helper-mode requires --vision-helper")
        flags.extend(["--vision-helper-mode", opts.vision_helper_mode])
        check_flags.append("--vision-helper-mode")
    ahelper = (opts.audio_helper or "").strip()
    if opts.audio_helper is not None and not ahelper:
        raise ValueError("--audio-helper must be a non-empty endpoint URL, asr[:<model>], whisper:<model.bin> "
                         "or cmd:<template>")
    # Bundle files (beside serve/universal_server.py) a managed helper spec needs at launch.
    check_files: dict[str, str] = {}
    if ahelper:
        flags.extend(["--audio-helper", ahelper])
        check_flags.append("--audio-helper")
        inner_ahelper = ahelper[5:].strip() if ahelper[:5].lower() == "live:" else ahelper
        if not inner_ahelper.lower().startswith(("http://", "https://")):
            # Managed whisper: and cmd: audio helpers landed in Wave-16Q alongside --video-audio.
            check_flags.append("--video-audio")
        if inner_ahelper.lower() == "asr" or inner_ahelper[:4].lower() == "asr:":
            # Wave-16R: the managed XPU/CPU speech-to-text helper ships as serve/audio_helper_server.py.
            check_files["audio_helper_server.py"] = "--audio-helper asr"
    if type(opts.video_audio) is not bool:
        raise ValueError("Invalid video_audio setting")
    if opts.video_audio:
        if not ahelper:
            raise ValueError("--video-audio requires --audio-helper")
        flags.append("--video-audio")
        check_flags.append("--video-audio")
    for flag, value in (("--tts-helper", opts.tts_helper), ("--cors-origins", opts.cors_origins),
                        ("--prefix-cache-dir", opts.prefix_cache_dir)):
        if value is not None and (not isinstance(value, str) or not value.strip() or "\x00" in value):
            raise ValueError(f"{flag} must be a non-empty string")
    tts = opts.tts_helper.strip() if opts.tts_helper else None
    if tts:
        if tts == "tts" or tts.startswith("tts:"):
            model, sep, device = ("auto" if tts == "tts" else tts[4:]).partition("@")
            if not model.strip() or (sep and (not device.strip() or "@" in device)):
                raise ValueError("--tts-helper expects tts or tts:<model>[@<device>]")
            check_files["tts_helper_server.py"] = "--tts-helper tts"
        elif tts.startswith("cmd:"):
            import shlex

            argv = shlex.split(tts[4:])
            if not all(any(key in arg for arg in argv) for key in ("{text}", "{wav}")):
                raise ValueError("--tts-helper cmd: requires both {text} and {wav}")
        else:
            parsed = urlsplit(tts)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.port == 0:
                raise ValueError("--tts-helper expects tts[:model[@device]], an HTTP(S) URL or cmd:<template>")
    ttl = opts.tts_helper_idle_ttl
    if ttl is not None:
        if type(ttl) not in (int, float) or not 0 <= ttl <= threading.TIMEOUT_MAX:
            raise ValueError("--tts-helper-idle-ttl must be a finite nonnegative duration")
    if opts.prefix_cache_dir:
        directory = Path(opts.prefix_cache_dir)
        if directory.exists() and not directory.is_dir():
            raise ValueError("--prefix-cache-dir needs a directory path")
    budget = opts.prefix_cache_max_bytes
    if budget is not None:
        if type(budget) is not int or not 0 < budget < 2**64:
            raise ValueError("--prefix-cache-max-bytes must be a positive 64-bit unsigned integer")
        if not opts.prefix_cache_dir:
            raise ValueError("--prefix-cache-max-bytes requires --prefix-cache-dir")
    for flag, value in (("--tts-helper", tts), ("--tts-helper-idle-ttl", ttl),
                        ("--cors-origins", opts.cors_origins), ("--prefix-cache-dir", opts.prefix_cache_dir),
                        ("--prefix-cache-max-bytes", budget)):
        if value is not None:
            flags.extend([flag, str(value)])
            check_flags.append(flag)
    if not flags:
        return []
    backend = _select_adapter(entry).name
    if backend == "b70-universal":
        bundle = _universal_bundle(entry, opts)
    elif backend == "inkling2":
        bundle, _, native_serve = _inkling_bundle(entry)
        if not native_serve:
            raise ValueError("Tool, sampling, and multimodal helper flags require a native Arcane serving bundle")
    else:
        raise ValueError("Tool, sampling, and multimodal helper flags require an Arcane serving bundle")
    if vhelper and opts.use_vision is not True and urlsplit(vhelper).scheme not in ("http", "https"):
        if "--vision-helper-card" not in check_flags:
            check_flags.append("--vision-helper-card")
    server_py = bundle / "serve" / "universal_server.py"
    for flag in check_flags:
        if flag == "--tool-dialect":
            ok, err = _server_supports_tool_dialect(server_py, opts.tool_dialect)
            if not ok:
                raise ValueError(err)
            continue
        if not _server_supports_flag(server_py, flag):
            raise ValueError(f"Installed Arcane bundle does not support {flag}. {BUNDLE_UPGRADE}")
    for name, option in check_files.items():
        if not (bundle / "serve" / name).is_file():
            raise ValueError(f"Installed Arcane bundle does not include serve/{name} (needed for {option})")
    return flags


@dataclass
class LaunchPlan:
    model_id: str
    model_path: str
    backend: str                     # "inkling2" | "llama-server"
    tier: int
    effective_quality: str
    requested_quality: str
    fidelity_badge: str
    quality_warning: str | None
    profile: str
    cards: list[int]
    topology_label: str
    ctx: int
    concurrency: int
    host: str
    port: int
    command: list[str]
    env: dict[str, str]
    cwd: str
    temp_files: list[str] = field(default_factory=list)
    ctxkeeper_command: list[str] | None = None
    ctxkeeper_port: int | None = None
    vision_helper_card: int | None = None
    host_cache_budget: dict[str, Any] | None = None
    lora: list[str] = field(default_factory=list)

    def cleanup_temp_files(self) -> None:
        for filename in self.temp_files:
            Path(filename).unlink(missing_ok=True)

    @property
    def reserved_cards(self) -> set[int]:
        cards = set(self.cards)
        if self.vision_helper_card is not None:
            cards.add(self.vision_helper_card)
        return cards


@dataclass
class WorkerHandle:
    plan: LaunchPlan
    process: subprocess.Popen
    log_path: Path
    started_at: float
    ctxkeeper_process: subprocess.Popen | None = None
    ctxkeeper_log_path: Path | None = None
    observed_spec_kind: str | None = None
    observed_spec_depth: int | None = None
    confirmed_fidelity_badge: str | None = None
    observed_vision: str | None = None
    observed_audio: str | None = None
    observed_tts: str | None = None
    observed_token2wav: str | None = None
    observed_max_slice_nums: int | None = None
    observed_omni_video_streaming: bool | None = None
    observed_native_omni: bool | None = None

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def base_url(self) -> str:
        host = "127.0.0.1" if self.plan.host in ("0.0.0.0", "::", "") else self.plan.host
        return f"http://{host}:{self.plan.port}"

    def ctxkeeper_url(self) -> str | None:
        if not self.plan.ctxkeeper_port:
            return None
        return f"http://127.0.0.1:{self.plan.ctxkeeper_port}"


def _load_host_ram_module(serve_dir: Path | None = None) -> Any:
    """Import arcane/serve/host_ram.py once as the shared host-RAM budget source of truth (#804).

    Searches explicit `serve_dir`, a repo checkout (`<repo>/arcane/serve`), and an installed
    zero-oneAPI release bundle (`find_installed_universal_engine() / "serve"`) so standalone
    `install-b70.sh` installs outside a git checkout still load `host_ram.py`.
    """
    candidates: list[Path] = []
    if serve_dir is not None:
        candidates.append(Path(serve_dir))
    candidates.append(Path(__file__).resolve().parents[2] / "arcane" / "serve")
    try:
        eng_dir = find_installed_universal_engine()
        if eng_dir is not None:
            candidates.append(Path(eng_dir) / "serve")
    except Exception:
        pass
    for cand in candidates:
        if (cand / "host_ram.py").is_file() and str(cand) not in sys.path:
            sys.path.append(str(cand))
    try:
        import host_ram as _hr  # type: ignore
        return _hr
    except ImportError:
        return None


def evaluate_plan_host_cache_budget(
    num_replicas: int,
    plan_env: dict[str, str],
    *,
    arch: str = "",
    kv: str = "",
    ctx: int = 0,
    ep_ranks: int = 1,
    environ: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, str | None, dict[str, str]]:
    """Compute aggregate host KV cache budget and advisory-only warnings (#804 / Wave EP)."""
    hr = _load_host_ram_module()
    if hr is None:
        return None, None, {}
    merged_env = dict(os.environ if environ is None else environ)
    merged_env.update(plan_env)
    mem_total_gib, mem_avail_gib = read_mem_gib()
    total_mib = int(round(mem_total_gib * 1024)) if mem_total_gib > 0 else None
    avail_mib = int(round(mem_avail_gib * 1024)) if mem_avail_gib > 0 else None
    if max(1, num_replicas) == 1 and str(arch or "").strip().lower() == DEEPSEEK41_ARCH:
        budget, auto_env = hr.plan_deepseek41_host_cache_sizing(
            environ=merged_env,
            ctx_tokens=ctx,
            kv=kv,
            ep_ranks=max(1, ep_ranks),
            mem_available_mib=avail_mib,
            mem_total_mib=total_mib,
        )
        return budget.to_dict(), budget.warning, auto_env
    budget = hr.plan_multi_replica_host_cache(
        num_replicas=max(1, num_replicas),
        environ=merged_env,
        mem_available_mib=avail_mib,
        mem_total_mib=total_mib,
        kv=kv,
        ctx_tokens=ctx,
        arch=arch,
    )
    snap_fwd: dict[str, str] = {}
    if hasattr(hr, "resolve_model_snapshot_env_forwarding"):
        snap_fwd, _ = hr.resolve_model_snapshot_env_forwarding(
            merged_env,
            arch=arch,
            resolved_per_replica_mib=(None if budget.invalid_env_error is not None else budget.per_replica_cap_mib),
            host_cache_disabled=(budget.status == "disabled"),
            cap_source=budget.cap_source,
        )
    return budget.to_dict(), budget.warning, snap_fwd


def _append_warning(existing: str | None, extra: str | None) -> str | None:
    if not extra:
        return existing
    if not existing:
        return extra
    if extra in existing:
        return existing
    return f"{existing}; {extra}"


def select_cards(
    opts: LaunchOptions,
    free_cards: list[int],
    profile: str,
    requested_ctx: int | None,
) -> list[int]:
    """Select B70 card indices honoring explicit --cards / --gpus or smart profile auto-selection."""
    if opts.cards:
        return list(opts.cards)

    avail = list(free_cards)
    if not avail:
        # Fallback if lock detection saw 0 or non-B70 host
        avail = [0]

    if opts.gpus is not None:
        n = int(opts.gpus)
        if n > len(avail):
            raise RuntimeError(
                f"Requested {n} GPU(s), but only {len(avail)} free B70 card(s) detected: {avail}"
            )
        return avail[:n]

    # Smart auto-selection by workload profile
    if profile == "concurrent":
        # 1xB70 handles c=32 @ 8K cleanly; 2xB70 DP doubles throughput/headroom for high concurrency/ctx
        if len(avail) >= 2 and (opts.concurrency > 32 or opts.ctx_per_session > 8192):
            return avail[:2]
        return avail[:1]

    if profile == "long-ctx":
        if requested_ctx and requested_ctx > 1048576:
            if len(avail) >= 4:
                return avail[:4]
            raise RuntimeError(f"--ctx {requested_ctx} requires 4xB70 TP=4, but only {len(avail)} free card(s): {avail}")
        if requested_ctx and requested_ctx > 515000:
            if len(avail) >= 2:
                return avail[:2]
            raise RuntimeError(f"--ctx {requested_ctx} requires >=2xB70 TP=2, but only {len(avail)} free card(s): {avail}")
        if len(avail) >= 4:
            return avail[:4]
        if len(avail) >= 2:
            return avail[:2]
        return avail[:1]

    # profile == "single": default to 1 card for snappy minimal footprint unless user asked for --gpus 2/4
    return avail[:1]


class Inkling2Adapter:
    """Tier-1 adapter for our custom Xe2 SYCL/ESIMD/XMX Inkling-2-Mini engine."""

    name = "inkling2"

    @staticmethod
    def supports(entry: ModelEntry) -> int:
        if entry.engine == "inkling2" or entry.architecture in ("inkling2", "inkling2_loop"):
            return 100
        return 0

    def plan(self, entry: ModelEntry, opts: LaunchOptions, free_cards: list[int]) -> LaunchPlan:
        if resolve_effective_lora_specs(entry, explicit_lora=opts.lora, use_lora=opts.use_lora, require_exists=False):
            raise ValueError("--lora requires a qwen35 or qwen35moe model on b70-universal")
        if opts.dflash is not None or opts.dflash_spec is not None:
            raise ValueError("Inkling-2 uses --draft <dflash2.gguf> instead of --dflash or --dflash-spec")
        validate_mtp_weights(entry, opts.mtp_weights, backend=self.name)
        validate_ple(entry, opts.ple, backend=self.name)
        if opts.mtp not in (None, 0):
            raise ValueError("Inkling-2 does not support --mtp; use --draft for its DFlash-2 drafter")
        if opts.lookup not in (None, 0):
            raise ValueError("Inkling-2 does not support --lookup (prompt lookup); use --draft for its DFlash-2 drafter")
        if opts.spec is not None:
            raise ValueError("--spec sets the DeepSeek-V4.1 DSpark depth; Inkling-2 runs its DFlash-2 drafter at a fixed "
                             "depth (use --no-drafter for the plain target)")
        if opts.quality not in VALID_QUALITIES:
            raise ValueError(f"Invalid --quality '{opts.quality}'. Choose from: {', '.join(VALID_QUALITIES)}")
        if opts.kv not in (None, "f16", "q8_0"):
            raise ValueError("Invalid --kv for Inkling-2, expected f16 or q8_0")
        if opts.kv == "q8_0" and opts.quality == "lossless":
            raise ValueError("--kv q8_0 requires --quality balanced or speed")
        if opts.profile not in VALID_PROFILES:
            raise ValueError(f"Invalid --profile '{opts.profile}'. Choose from: {', '.join(VALID_PROFILES)}")
        # Reject incompatible explicit --engine overrides before local model lookup or managed installs.
        explicit_inkling2_worker(entry.architecture)
        if not entry.local_path or not Path(entry.local_path).is_file():
            raise FileNotFoundError(f"Model file not installed locally for '{entry.id}'")
        draft_override = _checked_draft(opts)

        engine_dir, unified_bin, native_serve = _inkling_bundle(entry)
        if opts.kv == "q8_0" and not native_serve:
            raise ValueError("--kv q8_0 requires a native Inkling-2 wide worker")

        # Read engine manifest capabilities if present
        manifest: dict[str, Any] = {}
        mpath = engine_dir / "manifest.json"
        if mpath.is_file():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}

        # Quality negotiation (honest fallback)
        qualities_meta = manifest.get("qualities") or {
            "lossless": {"supported": True, "kv_cache": "FP16"},
            "balanced": {"supported": False, "fallback": "lossless"},
            "speed": {"supported": False, "fallback": "lossless"},
        }
        q_info = qualities_meta.get(opts.quality, {"supported": False, "fallback": "lossless"})
        quality_warning: str | None = None
        effective_quality = opts.quality
        if native_serve and opts.quality != "lossless":
            # _plan_universal checks native TP, single-sequence and wide arithmetic independently.
            pass
        elif not q_info.get("supported", False):
            if opts.strict_quality:
                raise ValueError(
                    f"Engine 'inkling2' ({manifest.get('version', 'local')}) does not yet support "
                    f"--quality {opts.quality} (--strict-quality set)."
                )
            effective_quality = q_info.get("fallback", "lossless")
            quality_warning = (
                f"inkling2 ({manifest.get('version', 'win48')}) does not yet implement FP8/lossy KV for "
                f"--quality {opts.quality}; falling back honestly to '{effective_quality}' (FP16 KV)."
            )

        on_card = engine_dir / "scripts" / "on-card.sh"
        if not WINDOWS and not on_card.is_file():
            # Fallback to lab on-card.sh when using /home/steve/inkling-serve directly
            lab_oc = Path("/home/steve/b70-optimization-lab/experiments/own-xpu-runtime/inkling2/scripts/on-card.sh")
            if lab_oc.is_file():
                on_card = lab_oc

        # M9 retired the positional Mega-Win #62 backend (`b70_engine <gguf> <card> ...`, --inkling2-legacy,
        # INK_SPLIT_PIPE): a post-M9 bundle serves Inkling-2-Mini natively through serve/universal_server.py.
        # Pinned pre-M9 bundles (e.g. arcane-v1.1-universal) also ship bin/b70_engine + serve/universal_server.py,
        # but that universal_server.py rejects --draft and never serves Inkling, and that b70_engine still runs the
        # legacy positional serve: such bundles keep server.py. Capability comes from the bundle, never from layout.
        server_py = engine_dir / "serve" / "universal_server.py"
        if native_serve and unified_bin is not None:
            return self._plan_universal(
                entry, opts, free_cards, engine_dir, unified_bin, server_py, manifest,
                effective_quality, quality_warning, draft_override,
            )
        if WINDOWS:
            raise RuntimeError("The legacy Inkling server requires on-card.sh. Use a native universal Windows bundle.")
        legacy_bin = unified_bin if unified_bin is not None else executable(engine_dir / "bin" / "ink_run")
        if not legacy_bin.is_file() or not (engine_dir / "server.py").is_file():
            raise RuntimeError(
                f"Inkling-2 engine bundle {engine_dir} is incomplete: a post-M9 bundle needs bin/b70_engine (or "
                "bin/arcane) + a native-Inkling serve/universal_server.py, and a pre-M9 bundle needs server.py + "
                "bin/b70_engine or bin/ink_run. Reinstall the current B70 runtime release."
            )

        srv_py = find_server_python()
        if not srv_py:
            raise RuntimeError(
                "No Python interpreter with aiohttp + jinja2 found for the pre-M9 inkling2 server.py.\n"
                f"Fix: python3 -m venv {get_b70_home() / 'venv'} && "
                f"{get_b70_home() / 'venv/bin/pip'} install aiohttp jinja2 pillow"
            )

        cards = select_cards(opts, free_cards, opts.profile, opts.ctx)
        cache_root = get_b70_home() / "cache" / "inkling2"
        lib_dir = cache_root / "lib"
        img_dir = cache_root / "img"
        lib_dir.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)

        # Pre-M9 bundle: its b70_engine (embeds the legacy positional single/TP/DFlash2 + wide serve) or the older
        # bin/ink_run & bin/ink_run_multi pair, under server.py.
        if unified_bin is not None:
            engine_bin = multi_bin = unified_bin
        else:
            engine_bin = executable(engine_dir / "bin" / "ink_run")
            multi_bin = executable(engine_dir / "bin" / "ink_run_multi")

        engine_env: dict[str, str] = {
            "INK_SERVE": "1",
            "INK_SERVE_CACHES": str(lib_dir),
        }
        p2p_opt = _validate_p2p_opt(opts.p2p)
        if p2p_opt is not None:
            engine_env["B70_TP_P2P"] = "0" if p2p_opt == "off" else "1"

        cfg: dict[str, Any] = {
            "model_name": entry.id,
            "host": opts.host,
            "port": opts.port,
            "shrink_min_prompt": 8192,
            "default_max_tokens": 32768,
            "on_card": str(on_card),
            "engine_bin": str(engine_bin),
            "engine_multi_bin": str(multi_bin),
            "gguf": str(Path(entry.local_path).resolve()),
            "library": str(lib_dir),
            "image_dir": str(img_dir),
            "load_at_start": True,
            "load_timeout_s": 300,
            "max_starts_15min": 8,
            "engine_env": engine_env,
        }

        if opts.profile == "concurrent":
            if draft_override is not None:
                raise ValueError("--draft runs one sequence; the Inkling-2 concurrent (wide) profile has no drafter")
            if not multi_bin.is_file():
                raise RuntimeError(f"Profile 'concurrent' requires {multi_bin}, which is missing.")
            n_cards = len(cards)
            seqs_per_card = max(2, (opts.concurrency + n_cards - 1) // n_cards)
            seq_ctx = opts.ctx_per_session
            cfg["cards"] = cards
            cfg["seqs_per_card"] = seqs_per_card
            cfg["seq_ctx"] = seq_ctx
            cfg["ctx_tiers"] = [seq_ctx]
            cfg["default_max_tokens"] = min(4096, seq_ctx)
            engine_env["INK_RING9"] = "auto"
            topology = f"{n_cards}xB70 DP wide (c={seqs_per_card * n_cards} @ {seq_ctx // 1024}K)"
            eff_ctx = seq_ctx
            eff_conc = seqs_per_card * n_cards
        else:
            # single or long-ctx
            if draft_override is not None:
                engine_env["INK_DRAFT"] = draft_override
                engine_env["INK_SPEC"] = "7"
            elif opts.use_drafter and entry.drafter_path and Path(entry.drafter_path).is_file():
                engine_env["INK_DRAFT"] = str(Path(entry.drafter_path).resolve())
                engine_env["INK_SPEC"] = "7"
            if opts.use_vision is True and entry.vision_path and Path(entry.vision_path).is_file():
                engine_env["INK_VISION"] = str(Path(entry.vision_path).resolve())

            n_cards = len(cards)
            if n_cards == 4:
                cfg["cards"] = [cards]
                cfg["tp4"] = True
                default_tiers = [65536, 131072, 300000, 515000, 1048576, 2097152]
                max_cap = 2097152
                topology = f"4xB70 TP=4 (cards {','.join(map(str, cards))})"
            elif n_cards == 2:
                cfg["cards"] = [cards]
                cfg["tp2"] = True
                default_tiers = [65536, 131072, 300000, 515000, 1048576]
                max_cap = 1048576
                topology = f"2xB70 TP=2 (cards {','.join(map(str, cards))})"
            elif n_cards == 1:
                cfg["cards"] = cards
                default_tiers = [65536, 131072, 300000, 515000]
                max_cap = 515000
                topology = f"1xB70 (card {cards[0]})"
            else:
                # 3 cards or >4 -> clamp to 2 or 4 cards for TP
                if n_cards > 4:
                    cards = cards[:4]
                    cfg["cards"] = [cards]
                    cfg["tp4"] = True
                    default_tiers = [65536, 131072, 300000, 515000, 1048576, 2097152]
                    max_cap = 2097152
                    topology = f"4xB70 TP=4 (cards {','.join(map(str, cards))})"
                else:
                    cards = cards[:2]
                    cfg["cards"] = [cards]
                    cfg["tp2"] = True
                    default_tiers = [65536, 131072, 300000, 515000, 1048576]
                    max_cap = 1048576
                    topology = f"2xB70 TP=2 (cards {','.join(map(str, cards))})"

            if opts.ctx:
                if opts.ctx > max_cap:
                    raise ValueError(f"Requested --ctx {opts.ctx} exceeds {topology} capacity ({max_cap})")
                cfg["ctx_tiers"] = sorted({opts.ctx} | {t for t in default_tiers if t >= opts.ctx})
                eff_ctx = opts.ctx
            elif opts.profile == "long-ctx":
                cfg["ctx_tiers"] = [max_cap]
                eff_ctx = max_cap
            else:
                cfg["ctx_tiers"] = default_tiers
                eff_ctx = default_tiers[0]
            eff_conc = 1

        env = build_sycl_env()
        bundled_lib = engine_dir / "lib"
        if bundled_lib.is_dir():
            add_runtime_path(env, bundled_lib)
        env["INK_LOCKS"] = str(get_locks_dir())

        drafter_label = Path(engine_env["INK_DRAFT"]).name if "INK_DRAFT" in engine_env else "plain"
        fidelity_badge = (
            f"LOSSLESS | FP16 KV | IEEE precise | {drafter_label} | "
            f"{'bit-exact 1xB70' if len(cards) == 1 else '0-ULP TP'}"
        )

        ctxk_cmd, ctxk_port = _plan_ctxkeeper(opts, entry.id)

        plan = LaunchPlan(
            model_id=entry.id,
            model_path=str(Path(entry.local_path).resolve()),
            backend=self.name,
            tier=1,
            effective_quality=effective_quality,
            requested_quality=opts.quality,
            fidelity_badge=fidelity_badge,
            quality_warning=quality_warning,
            profile=opts.profile,
            cards=cards,
            topology_label=topology,
            ctx=eff_ctx,
            concurrency=eff_conc,
            host=opts.host,
            port=opts.port,
            command=[srv_py, str(engine_dir / "server.py")],
            env=env,
            cwd=str(engine_dir),
            ctxkeeper_command=ctxk_cmd,
            ctxkeeper_port=ctxk_port,
        )
        cfg_dir = get_b70_home() / "run"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_cfg = tempfile.mkstemp(prefix="inkling2-cfg-", suffix=".json", dir=str(cfg_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as config_file:
                config_file.write(json.dumps(cfg, indent=2) + "\n")
            plan.temp_files.append(tmp_cfg)
            env["INK_SERVE_CONFIG"] = tmp_cfg
            return plan
        except BaseException:
            Path(tmp_cfg).unlink(missing_ok=True)
            raise

    @staticmethod
    def _inkling_tp(cards: list[int]) -> tuple[list[int], list[int], int]:
        """Clamp to the native 1x/TP2/TP4 topologies: (cards, ctx tiers, max ctx)."""
        if len(cards) >= 4:
            return cards[:4], [65536, 131072, 300000, 515000, 1048576, 2097152], 2097152
        if len(cards) >= 2:
            return cards[:2], [65536, 131072, 300000, 515000, 1048576], 1048576
        return cards[:1], [65536, 131072, 300000, 515000], 515000

    @staticmethod
    def _inkling_replica_cards(opts: LaunchOptions, free_cards: list[int]) -> list[int]:
        """One card per native wide replica: explicit --replica-cards, else --replicas (+ --cards), else auto."""
        if opts.replicas < 1:
            raise ValueError(f"Invalid --replicas {opts.replicas}; expected >= 1")
        if opts.replica_cards:
            cards: list[int] = []
            for raw_grp in opts.replica_cards.split(";"):
                grp = [x.strip() for x in raw_grp.split(",") if x.strip() != ""]
                if not grp:
                    continue
                if len(grp) != 1:
                    raise ValueError(
                        f"--replica-cards '{opts.replica_cards}': native Inkling-2 wide replicas are one card each "
                        "(no TP groups); use e.g. '0;1'"
                    )
                try:
                    c = int(grp[0])
                except ValueError:
                    raise ValueError(f"Invalid card '{grp[0]}' in --replica-cards '{opts.replica_cards}'") from None
                if c < 0:
                    raise ValueError(f"Invalid card {c} in --replica-cards '{opts.replica_cards}'")
                if c in cards:
                    raise ValueError(f"Duplicate card {c} across --replica-cards '{opts.replica_cards}'")
                cards.append(c)
            if not cards:
                raise ValueError(f"Empty --replica-cards '{opts.replica_cards}'")
            if opts.replicas > 1 and len(cards) != opts.replicas:
                raise ValueError(
                    f"--replicas ({opts.replicas}) does not match --replica-cards group count ({len(cards)})"
                )
            if opts.cards and sorted(opts.cards) != sorted(cards):
                raise ValueError(f"--cards {opts.cards} conflicts with --replica-cards '{opts.replica_cards}'")
            return cards
        if opts.replicas > 1:
            n_rep = opts.replicas
            if opts.cards:
                if len(opts.cards) != n_rep or len(set(opts.cards)) != n_rep:
                    raise ValueError(
                        f"--cards {opts.cards} must name exactly {n_rep} distinct card(s) for --replicas {n_rep} "
                        "(native Inkling-2 wide replicas are one card each)"
                    )
                return list(opts.cards)
            if len(free_cards) < n_rep:
                raise RuntimeError(
                    f"Requested {n_rep} Inkling-2 wide replica(s), but only {len(free_cards)} free B70 card(s) "
                    f"detected: {free_cards}"
                )
            return list(free_cards[:n_rep])
        cards = select_cards(opts, free_cards, "concurrent", opts.ctx)
        if not cards:
            raise RuntimeError("No free B70 card available for Inkling-2-Mini")
        return cards

    def _plan_universal(
        self,
        entry: ModelEntry,
        opts: LaunchOptions,
        free_cards: list[int],
        engine_dir: Path,
        engine_bin: Path,
        server_py: Path,
        manifest: dict[str, Any],
        effective_quality: str,
        quality_warning: str | None,
        draft_override: str | None = None,
    ) -> LaunchPlan:
        """Post-M9 native Inkling-2-Mini: stdlib universal_server.py over `b70_engine --model ... --serve`."""
        model_path = str(Path(entry.local_path).resolve())
        cmd = [
            sys.executable,
            str(server_py),
            "--engine-bin", str(engine_bin),
            "--tokhelper", "native",
            *_maybe_native_tokenizer_helper(engine_bin, server_py, "native"),
            "--model", model_path,
            "--model-name", entry.id,
        ]
        # The legacy inkling2 scripts/on-card.sh leaves every GPU visible (all replicas would land on card 0) and
        # rejects comma-separated TP groups, so it is never handed to universal_server.py. Only a wrapper the bundle
        # declares universal-compatible is used; otherwise universal_server.py passes --card/--cards directly.
        wrapper_rel = manifest.get("universal_card_wrapper") if isinstance(manifest, dict) else None
        if not WINDOWS and isinstance(wrapper_rel, str) and wrapper_rel.strip():
            wrapper = (engine_dir / wrapper_rel).resolve()
            if wrapper.is_file() and engine_dir.resolve() in wrapper.parents:
                cmd += ["--on-card", str(wrapper)]
        draft_path: str | None = None
        notes: list[str] = []
        # An explicit multi-slot Balanced/Speed request selects the one-card wide worker even
        # with the default profile. Keep explicit replica groups and multi-card plans opt-in.
        if (opts.profile == "single" and opts.quality != "lossless" and (opts.slots or 0) > 1
                and opts.replicas == 1 and not opts.replica_cards):
            selected = select_cards(opts, free_cards, opts.profile, opts.ctx)
            if len(selected) == 1:
                opts = replace(opts, profile="concurrent", cards=selected, ctx_per_session=opts.ctx or opts.ctx_per_session)
        if opts.profile != "concurrent" and (
            (opts.slots is not None and opts.slots > 1) or opts.replicas > 1 or opts.replica_cards
        ):
            raise ValueError(
                "--slots/--replicas/--replica-cards apply to native Inkling-2-Mini only with --profile concurrent "
                "(single/long-ctx run one sequence on 1x/TP2/TP4)."
            )

        wide = False
        if opts.profile == "concurrent":
            # Native wide decoding runs on one card; more cards become one-card data-parallel replicas.
            cards = self._inkling_replica_cards(opts, free_cards)
            n_cards = len(cards)
            if opts.slots is not None:
                if not (1 <= opts.slots <= 32):
                    raise ValueError(f"Invalid --slots {opts.slots}; expected 1..32")
                slots = opts.slots
            else:
                slots = max(2, min(32, (opts.concurrency + n_cards - 1) // n_cards))
            # universal_server.py starts the wide worker only for more than one slot; --slots 1 is the one-sequence
            # worker (with its one-card NVFP4 DPAS), whatever the profile.
            wide = slots > 1
            if wide and draft_override is not None:
                raise ValueError(
                    f"--draft runs one sequence (--slots 1); native Inkling-2 wide decoding ({slots} slots) has no "
                    "drafter. Use --profile single, or --slots 1."
                )
            eff_ctx = opts.ctx_per_session
            cmd += ["--card", str(cards[0]), "--ctx", str(eff_ctx), "--slots", str(slots)]
            if n_cards > 1:
                cmd += ["--replicas", str(n_cards), "--replica-cards", ";".join(map(str, cards))]
            worker = "wide" if wide else "single-slot"
            topology = f"{n_cards}xB70 DP {worker} (c={slots * n_cards} @ {eff_ctx // 1024}K, {slots} slots/card)"
            eff_conc = slots * n_cards
        else:
            cards = select_cards(opts, free_cards, opts.profile, opts.ctx)
            if not cards:
                raise RuntimeError("No free B70 card available for Inkling-2-Mini")
            cards, default_tiers, max_cap = self._inkling_tp(cards)
            if len(cards) == 1:
                topology = f"1xB70 (card {cards[0]})"
            else:
                topology = f"{len(cards)}xB70 TP={len(cards)} (cards {','.join(map(str, cards))})"
            if opts.ctx:
                if opts.ctx > max_cap:
                    raise ValueError(f"Requested --ctx {opts.ctx} exceeds {topology} capacity ({max_cap})")
                eff_ctx = opts.ctx
            elif opts.profile == "long-ctx":
                eff_ctx = max_cap
            else:
                eff_ctx = default_tiers[0]
            cmd += ["--card", str(cards[0]), "--ctx", str(eff_ctx)]
            if len(cards) > 1:
                cmd += ["--cards", ",".join(map(str, cards))]
            if draft_override is not None:
                draft_path = draft_override
            elif opts.use_drafter and entry.drafter_path and Path(entry.drafter_path).is_file():
                draft_path = str(Path(entry.drafter_path).resolve())
            if draft_path is not None:
                cmd += ["--draft", draft_path, "--spec", "7"]
            eff_conc = 1
        if draft_override is not None and draft_path is None:
            # Concurrent profile on the one-sequence worker (--slots 1): the explicit drafter still applies.
            draft_path = draft_override
            cmd += ["--draft", draft_path, "--spec", "7"]
        projector = _vision_projector(entry, opts, eligible=not wide)
        if projector:
            # Native Inkling-2 encodes images on the one-sequence worker (universal_server.py routes image parts
            # when the worker reports vision=1); the wide worker protocol has no image command.
            if wide:
                notes.append("vision mmproj not loaded: the native Inkling-2 wide worker has no image command "
                             "(text-only); use --profile single/long-ctx or --slots 1 for images")
            elif _server_supports_flag(server_py, "--vision"):
                cmd += ["--vision", str(projector.resolve())]
            elif opts.use_vision is True:
                notes.append("vision mmproj not loaded: the installed universal_server.py predates --vision (text-only)")
        # Concurrent replicas are one card each. Run for lossless too: native TP environment refusals apply there.
        tp_group = opts.profile != "concurrent" and len(cards) > 1
        mode = _negotiate_inkling_native_quality(
            opts, manifest, engine_bin, wide=wide, n_cards=len(cards) if tp_group else 1)
        effective_quality = mode.quality
        if mode.warning:
            quality_warning = "; ".join(filter(None, (quality_warning, mode.warning)))
        p2p_opt = _validate_p2p_opt(opts.p2p)
        if p2p_opt is not None and _server_supports_flag(server_py, "--p2p"):
            cmd += ["--p2p", p2p_opt]
        cmd += ["--mode", effective_quality]
        if effective_quality != "lossless":
            if _server_supports_flag(server_py, "--kv"):
                cmd += ["--kv", "q8_0" if mode.wide_q8 else "f16"]
            elif wide and opts.kv is not None:
                raise ValueError("Installed universal_server.py cannot forward an explicit --kv override")
        cmd += ["--host", opts.host, "--port", str(opts.port)]

        env = build_sycl_env()
        bundled_lib = engine_dir / "lib"
        if bundled_lib.is_dir():
            add_runtime_path(env, bundled_lib)
        env["INK_LOCKS"] = str(get_locks_dir())
        if p2p_opt is not None:
            env["B70_TP_P2P"] = "0" if p2p_opt == "off" else "1"
        if opts.lookup is not None:
            env["B70_PROMPT_LOOKUP"] = str(opts.lookup)

        drafter_label = Path(draft_path).name if draft_path else "plain"
        if effective_quality == "lossless":
            fidelity_badge = (
                f"LOSSLESS | FP16 KV | IEEE precise | {drafter_label} | "
                f"{'bit-exact 1xB70' if len(cards) == 1 or opts.profile == 'concurrent' else '0-ULP TP'}"
            )
        elif tp_group:
            fidelity_badge = (
                f"{effective_quality.upper()} | FP16 KV | partial TP sums (can change tokens) | {drafter_label} | "
                f"TP={len(cards)}"
            )
        else:
            rows = "2..512" if wide else "4..8"
            kv_label = "Q8_0" if mode.wide_q8 else "FP16"
            dpas_label = f" | NVFP4 FP16 DPAS at {rows} rows" if not wide or mode.wide_dpas else ""
            fidelity_badge = (
                f"{effective_quality.upper()} | {kv_label} KV{dpas_label} (can change tokens) | "
                f"{drafter_label} | " + ("1xB70" if len(cards) == 1 else f"{len(cards)}xB70 DP (1xB70 each)")
            )
        if notes:
            quality_warning = "; ".join(([quality_warning] if quality_warning else []) + notes)
        hc_budget, hc_warn, hc_snap_env = evaluate_plan_host_cache_budget(
            max(1, len(cards)) if opts.profile == "concurrent" else 1,
            env,
            arch=entry.architecture or "inkling2",
            kv="q8_0" if mode.wide_q8 else "f16",
            ctx=eff_ctx,
        )
        for sk, sv in hc_snap_env.items():
            if env.get(sk, "") == "":
                env[sk] = sv
        quality_warning = _append_warning(quality_warning, hc_warn)
        ctxk_cmd, ctxk_port = _plan_ctxkeeper(opts, entry.id)
        return LaunchPlan(
            model_id=entry.id,
            model_path=model_path,
            backend=self.name,
            tier=1,
            effective_quality=effective_quality,
            requested_quality=opts.quality,
            fidelity_badge=fidelity_badge,
            quality_warning=quality_warning,
            profile=opts.profile,
            cards=cards,
            topology_label=topology,
            ctx=eff_ctx,
            concurrency=eff_conc,
            host=opts.host,
            port=opts.port,
            command=cmd,
            env=env,
            cwd=str(engine_dir),
            temp_files=[],
            ctxkeeper_command=ctxk_cmd,
            ctxkeeper_port=ctxk_port,
            host_cache_budget=hc_budget,
        )


class B70UniversalAdapter:
    """Tier-1 native Xe2 SYCL universal GGUF adapter (llama, qwen2, qwen3, phi3) with FP16 & Q8_0 KV."""

    name = "b70-universal"

    @staticmethod
    def single_cards(arch: str, cards: list[int]) -> list[int]:
        if arch not in B70_UNIVERSAL_TP_ARCHS:
            return cards[:1]
        return cards[:4] if len(cards) >= 4 else cards[:2]

    @staticmethod
    def supports(entry: ModelEntry) -> int:
        if entry.engine == "b70-universal":
            return 80
        # Do not steal entries explicitly assigned to llama-server (e.g. unrecognized local MoE GGUFs)
        if entry.engine == "llama-server":
            return 0
        if (entry.architecture or "").lower() in B70_UNIVERSAL_ARCHS:
            return 80
        return 0

    def plan(self, entry: ModelEntry, opts: LaunchOptions, free_cards: list[int]) -> LaunchPlan:
        mtp_weights_path = validate_mtp_weights(entry, opts.mtp_weights, backend=self.name)
        ple_path = validate_ple(entry, opts.ple, backend=self.name)
        if opts.quality not in VALID_QUALITIES:
            raise ValueError(f"Invalid --quality '{opts.quality}'. Choose from: {', '.join(VALID_QUALITIES)}")
        if opts.profile not in VALID_PROFILES:
            raise ValueError(f"Invalid --profile '{opts.profile}'. Choose from: {', '.join(VALID_PROFILES)}")
        # A GGUF file, or a local HF safetensors checkpoint directory (config.json + shards, e.g. Qwen4 XeBit4).
        if not entry.local_path or not (Path(entry.local_path).is_file() or is_safetensors_model_dir(entry.local_path)):
            raise FileNotFoundError(f"Model file not installed locally for '{entry.id}'")
        draft_path = _checked_draft(opts)
        arch_low = (entry.architecture or "").lower()
        lora_specs = resolve_effective_lora_specs(
            entry,
            explicit_lora=opts.lora,
            use_lora=opts.use_lora,
            require_exists=True,
        )
        if lora_specs and arch_low not in LORA_UNIVERSAL_ARCHS:
            raise ValueError(
                f"--lora requires arch 'qwen35' or 'qwen35moe' on b70-universal (got {entry.architecture!r})"
            )
        if arch_low == "qwen4exp" and ple_path is None and entry.ple_path:
            ple_path = validate_ple(entry, entry.ple_path, backend=self.name)
        if arch_low == DEEPSEEK41_ARCH:
            return self._plan_deepseek41(entry, opts, free_cards, draft_path, ple_override=ple_path)
        muse_depth = None
        lfm_dspark_depth = None
        if arch_low == "muse-glimmer":
            self._validate_muse_gpus(opts.gpus)
            if (opts.mtp not in (None, 0) or opts.mtp_adaptive or opts.mtp_tau is not None
                    or opts.mtp_tau_cum is not None):
                raise ValueError("Muse Glimmer has no MTP head. Use --draft with the DFlash-2 GGUF.")
            if opts.spec is not None and draft_path is None:
                raise ValueError("Muse Glimmer --spec requires --draft <DFlash-2.gguf>")
            if draft_path and opts.spec is not None:
                muse_depth = opts.spec
                if type(muse_depth) is not int or not 1 <= muse_depth <= 15:
                    raise ValueError("Muse Glimmer --spec must be an integer in 1..15")
        elif arch_low in LFM_DSPARK_ARCHS:
            if opts.spec is not None and draft_path is None:
                raise ValueError("LFM2.5 MoE (lfm2moe) --spec requires --draft <DSpark.gguf>")
            if draft_path is not None:
                if (opts.mtp not in (None, 0) or opts.mtp_adaptive or opts.mtp_tau is not None
                        or opts.mtp_tau_cum is not None or mtp_weights_path is not None):
                    raise ValueError("LFM2.5 MoE (lfm2moe) has no MTP head. Use --draft with --spec 1..7.")
                if opts.lookup:
                    raise ValueError("LFM2.5 MoE (lfm2moe) --draft (DSpark) cannot be combined with --lookup > 0.")
                if opts.use_vision is True:
                    raise ValueError("LFM2.5 MoE (lfm2moe) --draft (DSpark) cannot be combined with --vision.")
                if opts.spec is not None:
                    lfm_dspark_depth = opts.spec
                    if type(lfm_dspark_depth) is not int or not 1 <= lfm_dspark_depth <= LFM_DSPARK_SPEC_MAX:
                        raise ValueError(
                            f"LFM2.5 MoE (lfm2moe) --spec must be an integer in 1..{LFM_DSPARK_SPEC_MAX}"
                        )
        elif opts.spec is not None:
            raise ValueError(
                f"--spec sets the DeepSeek-V4.1 DSpark depth (or LFM2.5 MoE DSpark / Muse DFlash-2 depth); "
                f"arch='{arch_low}' uses --mtp (MTP drafters) or --dflash-spec (Qwen4 DFlash-2)"
            )
        if opts.slots is not None and (type(opts.slots) is not int or opts.slots < 1 or opts.slots > 32):
            raise ValueError(f"Invalid --slots {opts.slots}; expected 1..32")
        single_slot = arch_low in B70_UNIVERSAL_LFM_ARCHS or arch_low == "muse-glimmer"
        if arch_low == "muse-glimmer" and opts.slots not in (None, 1):
            _validate_muse_multislot_pair(find_installed_universal_engine(), opts.slots)
            if opts.gpus is not None and opts.gpus != 1:
                raise ValueError("Muse Glimmer --slots > 1 requires 1 card per replica")
            if draft_path is not None:
                raise ValueError("Muse Glimmer --slots > 1 does not support --draft; omit --draft or use --slots 1.")
            if (opts.mtp not in (None, 0) or opts.mtp_adaptive or opts.mtp_tau is not None
                    or opts.mtp_tau_cum is not None or opts.mtp_weights is not None):
                raise ValueError("Muse Glimmer --slots > 1 does not support MTP options (--mtp/--mtp-adaptive).")
            if opts.lookup:
                raise ValueError("Muse Glimmer --slots > 1 does not support --lookup.")
            if opts.use_vision is True or opts.use_vision not in (False, None, "auto"):
                raise ValueError("Muse Glimmer --slots > 1 does not support --vision.")
            if opts.prefix_cache_dir or opts.prefix_cache_max_bytes is not None:
                raise ValueError("Muse Glimmer --slots > 1 does not support host prefix caching (--prefix-cache-dir).")
            temp = getattr(opts, "temperature", getattr(opts, "temp", None))
            top_p = getattr(opts, "top_p", None)
            top_k = getattr(opts, "top_k", None)
            min_p = getattr(opts, "min_p", None)
            rep = getattr(opts, "repetition_penalty", None)
            if ((temp is not None and temp > 0) or (top_p is not None and top_p != 1.0)
                    or top_k not in (None, 0) or min_p not in (None, 0) or rep not in (None, 1)):
                raise ValueError("Muse Glimmer --slots > 1 supports greedy decoding only.")
        elif single_slot and opts.slots not in (None, 1):
            raise ValueError(
                f"Architecture '{arch_low}' requires --slots 1; use --replicas for concurrent requests."
            )
        if opts.slots is not None:
            eff_slots = opts.slots
        elif opts.profile == "concurrent" and not single_slot:
            eff_slots = max(1, min(32, int(opts.concurrency)))
        else:
            eff_slots = 1

        _validate_lookup_opt(opts.lookup)
        explicit_dflash = normalize_dflash_dir(opts.dflash, model_path=entry.local_path, architecture=arch_low)
        if opts.dflash_spec is not None and (type(opts.dflash_spec) is not int or not 1 <= opts.dflash_spec <= 7):
            raise ValueError("--dflash-spec must be an integer in 1..7")
        if explicit_dflash is not None:
            if arch_low != "qwen4exp":
                raise ValueError("--dflash requires a Qwen4 (qwen4exp) target model")
            if not opts.use_drafter:
                raise ValueError("--dflash cannot be combined with --no-drafter")
            if draft_path is not None:
                raise ValueError("--dflash and --draft are mutually exclusive")
            if opts.lookup:
                raise ValueError("--dflash cannot be combined with --lookup > 0")
            if (opts.mtp is not None and opts.mtp > 0) or opts.mtp_adaptive or mtp_weights_path is not None:
                raise ValueError("--dflash cannot be combined with --mtp > 0, --mtp-adaptive or --mtp-weights")
            if eff_slots > 8:
                raise ValueError(f"--dflash requires --slots 1..8 (got {eff_slots})")
        if draft_path is not None and arch_low != "muse-glimmer" and arch_low not in LFM_DSPARK_ARCHS:
            if arch_low not in DRAFT_UNIVERSAL_ARCHS:
                raise ValueError(
                    f"--draft takes an external MTP drafter GGUF for Gemma-4 or Qwen3.5–3.8 (or an Inkling-2 or Muse "
                    f"DFlash-2 drafter, or a DeepSeek-V4.1 / LFM2.5 MoE DSpark drafter); got arch={entry.architecture!r}. "
                    "Qwen4 uses --mtp / --mtp-weights (or --dflash <dir> for a Qwen4 DFlash-2 drafter directory)."
                )
            if opts.mtp is not None and opts.mtp > DRAFT_MTP_MAX:
                raise ValueError(f"Invalid --mtp {opts.mtp} with --draft; the MTP drafter depth is 0..{DRAFT_MTP_MAX}")

        if opts.mtp is not None and (opts.mtp < 0 or opts.mtp > 7):
            raise ValueError(f"Invalid --mtp {opts.mtp}; expected 0..7")
        eff_mtp = opts.mtp
        if eff_mtp is None and not opts.use_drafter and arch_low == "qwen4exp":
            eff_mtp = 0

        if eff_mtp and draft_path is None and arch_low != "qwen4exp" and not opts.lookup:
            if arch_low not in QWEN35_EMBEDDED_MTP_ARCHS or not embedded_mtp_layers(entry):
                raise ValueError("MTP requires a qwen4exp model, embedded Qwen3.5 nextn layers or --draft")
            if eff_mtp > DRAFT_MTP_MAX:
                raise ValueError(f"Embedded Qwen3.5 MTP requires --mtp 1..{DRAFT_MTP_MAX} (got {eff_mtp})")
            if eff_slots != 1 and (
                (opts.gpus is not None and opts.gpus > 1)
                or (opts.cards is not None and len(opts.cards) > max(1, opts.replicas))
                or (opts.replica_cards and any(len(g.split(",")) > 1 for g in opts.replica_cards.split(";")))
            ):
                raise ValueError(
                    f"Embedded Qwen3.5 MTP with --slots > 1 requires 1 card per replica (got --slots {eff_slots})"
                )

        engine_dir = _universal_bundle(entry, opts)

        server_py = engine_dir / "serve" / "universal_server.py"
        eff_dflash = explicit_dflash
        if explicit_dflash is not None:
            if not _server_supports_flag(server_py, "--dflash"):
                raise ValueError("Installed Arcane bundle does not support --dflash; update the B70 runtime release.")
        elif (arch_low == "qwen4exp" and opts.use_drafter and opts.mtp is None and not opts.mtp_adaptive
              and mtp_weights_path is None and not opts.lookup and eff_slots <= 8
              and _auto_qwen4_dflash(entry.drafter_path) and _server_supports_flag(server_py, "--dflash")):
            eff_dflash = entry.drafter_path
        if opts.dflash_spec is not None:
            if eff_dflash is None:
                raise ValueError("--dflash-spec requires --dflash <dir> (or an auto-discovered Qwen4 DFlash-2 drafter)")
            if not _server_supports_flag(server_py, "--dflash-spec"):
                raise ValueError("Installed Arcane bundle does not support --dflash-spec; update the B70 runtime release.")

        is_minicpmo55 = _is_minicpmo55_entry(entry)
        quality_warning: str | None = None
        if arch_low == "muse-glimmer" or is_minicpmo55:
            kv_label = "muse-glimmer" if arch_low == "muse-glimmer" else "minicpm-o-5.5"
            if opts.kv not in (None, "f16", "q8", "q8_0"):
                raise ValueError(f"--kv for {kv_label} must be f16 or q8_0 (got {opts.kv!r})")
            if opts.kv in ("q8", "q8_0") and opts.quality == "lossless":
                raise ValueError(f"{kv_label} --kv q8_0 is not supported with lossless quality (use --quality balanced or --kv f16)")
        if opts.quality == "lossless":
            kv_arg = "f16"
            mode_arg = "lossless"
            effective_quality = "lossless"
            fidelity_badge = "LOSSLESS | FP16 KV | IEEE strict (Arcane Xe2)"
        elif arch_low == "muse-glimmer" or is_minicpmo55:
            if opts.quality == "speed" and is_minicpmo55:
                if opts.strict_quality:
                    raise ValueError(
                        "Engine 'b70-universal' supports lossless (FP16 KV) and balanced (FP16 KV default) "
                        "for minicpm-o-5.5; speed tier is qwen4exp-only (--strict-quality set)."
                    )
                mode_arg = effective_quality = "balanced"
                quality_warning = (
                    "minicpm-o-5.5 runs 'balanced' with FP16 KV by default for --quality speed."
                )
            else:
                mode_arg = effective_quality = opts.quality
            if opts.kv in ("q8", "q8_0"):
                kv_arg = "q8_0"
                fidelity_badge = f"{mode_arg.upper()} | Q8_0 KV | Arcane Xe2"
            else:
                kv_arg = "f16"
                fidelity_badge = f"{mode_arg.upper()} | FP16 KV | Arcane Xe2"
        elif opts.quality == "balanced":
            kv_arg = "q8"
            mode_arg = "balanced"
            effective_quality = "balanced"
            fidelity_badge = "BALANCED | Q8_0 KV -47% VRAM | Near-lossless (Arcane Xe2)"
        else:
            if arch_low == "qwen4exp":
                kv_arg = "q8"
                mode_arg = "speed"
                effective_quality = "speed"
                fidelity_badge = "SPEED | Q8_0 KV + MoE top-6 + Relaxed Spec (Arcane Xe2)"
            else:
                if opts.strict_quality:
                    raise ValueError(
                        f"Engine 'b70-universal' supports lossless (FP16 KV) and balanced (Q8_0 KV) for arch='{arch_low}'; "
                        "speed tier is currently qwen4exp-only (--strict-quality set)."
                    )
                kv_arg = "q8"
                mode_arg = "balanced"
                effective_quality = "balanced"
                fidelity_badge = "BALANCED | Q8_0 KV -47% VRAM | Near-lossless (Arcane Xe2)"
                quality_warning = (
                    f"b70-universal uses Q8_0 KV for --quality speed on arch='{arch_low}'; "
                    "running at 'balanced' (Q8_0 KV)."
                )
        replica_groups: list[str] = []
        if opts.replicas < 1:
            raise ValueError(f"Invalid --replicas {opts.replicas}; expected >= 1")
        if opts.replica_cards:
            parsed_groups: list[list[int]] = []
            seen_cards: set[int] = set()
            for raw_grp in opts.replica_cards.split(";"):
                grp = [int(x.strip()) for x in raw_grp.split(",") if x.strip() != ""]
                if not grp:
                    continue
                for c in grp:
                    if c in seen_cards:
                        raise ValueError(
                            f"Duplicate card {c} across --replica-cards '{opts.replica_cards}'"
                        )
                    seen_cards.add(c)
                parsed_groups.append(grp)
            if not parsed_groups:
                raise ValueError(f"Empty --replica-cards '{opts.replica_cards}'")
            if opts.replicas > 1 and len(parsed_groups) != opts.replicas:
                raise ValueError(
                    f"--replicas ({opts.replicas}) does not match --replica-cards group count ({len(parsed_groups)})"
                )
            if arch_low not in B70_UNIVERSAL_TP_ARCHS and any(len(g) > 1 for g in parsed_groups):
                raise ValueError(
                    f"Architecture '{entry.architecture}' runs on 1 card per replica "
                    f"(got --replica-cards '{opts.replica_cards}')"
                )
            cards = [c for g in parsed_groups for c in g]
            replica_groups = [",".join(map(str, g)) for g in parsed_groups]
        elif opts.replicas > 1:
            n_rep = opts.replicas
            if opts.cards:
                if len(opts.cards) < n_rep or len(opts.cards) % n_rep != 0:
                    raise ValueError(
                        f"--cards ({opts.cards}) count must be a positive multiple of --replicas ({n_rep})"
                    )
                tp_per_rep = len(opts.cards) // n_rep
                if arch_low not in B70_UNIVERSAL_TP_ARCHS and tp_per_rep > 1:
                    raise ValueError(
                        f"Architecture '{entry.architecture}' runs on 1 card per replica "
                        f"(got {len(opts.cards)} cards across {n_rep} replicas)"
                    )
                cards = list(opts.cards)
            else:
                tp_per_rep = int(opts.gpus) if opts.gpus is not None else 1
                if arch_low not in B70_UNIVERSAL_TP_ARCHS:
                    tp_per_rep = 1
                total_needed = n_rep * tp_per_rep
                if len(free_cards) < total_needed:
                    raise RuntimeError(
                        f"Requested {n_rep} replica(s) x {tp_per_rep} GPU(s) ({total_needed} cards), "
                        f"but only {len(free_cards)} free B70 card(s) detected: {free_cards}"
                    )
                cards = list(free_cards[:total_needed])
            replica_groups = [
                ",".join(map(str, cards[i * tp_per_rep : (i + 1) * tp_per_rep]))
                for i in range(n_rep)
            ]
        else:
            cards = select_cards(opts, free_cards, "single", opts.ctx)
            if arch_low == "muse-glimmer" and len(cards) not in (1, 2, 4):
                raise ValueError("Muse Glimmer needs 1, 2 or 4 cards")
            cards = self.single_cards(arch_low, cards)

        muse_tp = False
        if arch_low == "muse-glimmer":
            if opts.replica_cards and opts.cards and list(opts.cards) != cards:
                raise ValueError(f"--cards {opts.cards} conflicts with --replica-cards '{opts.replica_cards}'")
            widths = [len(g.split(",")) for g in replica_groups] or [len(cards)]
            if (any(n not in (1, 2, 4) for n in widths) or len(set(cards)) != len(cards)
                    or any(type(c) is not int or c < 0 for c in cards)):
                raise ValueError("Muse Glimmer needs 1, 2 or 4 distinct non-negative cards per replica")
            if eff_slots > 1 and any(n != 1 for n in widths):
                raise ValueError("Muse Glimmer --slots > 1 requires 1 card per replica")
            if opts.gpus is not None and any(n != opts.gpus for n in widths):
                raise ValueError("Muse Glimmer --gpus must match the number of cards per replica")
            muse_tp = max(widths) > 1

        # The universal worker takes --ctx per slot, including on each replica.
        default_ctx = {"single": 8192, "concurrent": opts.ctx_per_session, "long-ctx": 32768}[opts.profile]
        eff_ctx = opts.ctx or default_ctx

        replica_widths = [len(g.split(",")) for g in replica_groups] if replica_groups else [len(cards)]
        single_card_per_replica = all(w <= 1 for w in replica_widths)
        if lora_specs and not single_card_per_replica:
            raise ValueError(
                f"--lora requires 1 card per replica (got {max(replica_widths)} cards per replica)"
            )
        if (eff_mtp and draft_path is None and arch_low in QWEN35_EMBEDDED_MTP_ARCHS
                and not opts.lookup and eff_slots != 1 and not single_card_per_replica):
            raise ValueError(
                f"Embedded Qwen3.5 MTP with --slots > 1 requires 1 card per replica "
                f"(got {max(replica_widths)} cards, --slots {eff_slots})"
            )

        engine_bin = universal_engine_binary(engine_dir)
        # Auto-MTP is optional. Older bundles still serve the plain Qwen target.
        # Skip auto-MTP when a LoRA adapter is active (prevents --lora + --mtp
        # warning on models like ajax-9b; an explicit --mtp N still wins).
        if (eff_mtp is None and draft_path is None and opts.use_drafter and eff_slots == 1
                and not lora_specs
                and arch_low in QWEN35_EMBEDDED_MTP_ARCHS and embedded_mtp_layers(entry) >= 1
                and not lora_specs and supports_embedded_mtp(engine_bin)):
            eff_mtp = QWEN35_EMBEDDED_MTP_DEFAULT
        tok_bin = executable(engine_dir / "bin" / "tokhelper")
        on_card = engine_dir / "scripts" / "on-card.sh"
        tok_arg = "native" if (arch_low in ("qwen4exp", "muse-glimmer") or not tok_bin.is_file()) else str(tok_bin)
        if opts.lookup is not None and opts.lookup > 0:
            if arch_low not in PROMPT_LOOKUP_ARCHS:
                raise ValueError(
                    f"--lookup (prompt lookup) is not supported for arch='{arch_low}' on b70-universal; supported: "
                    + ", ".join(sorted(PROMPT_LOOKUP_ARCHS)))
            if draft_path is not None:
                raise ValueError("--lookup and --draft are mutually exclusive (one drafter per sequence)")
            if eff_mtp not in (None, 0) or mtp_weights_path is not None:
                raise ValueError("--lookup and --mtp/--mtp-weights are mutually exclusive (one drafter per sequence)")
            if eff_slots > 1:
                raise ValueError(
                    f"--lookup runs one sequence per replica (--slots 1); got {eff_slots} slots. "
                    "Use --profile single/long-ctx, or --slots 1 (with --replicas for parallel requests).")
            if not _engine_supports_lookup(engine_bin):
                raise ValueError(
                    f"The bundled engine ({engine_bin}) predates prompt lookup and would ignore --lookup; "
                    "update the B70 runtime release.")
        if opts.lookup is not None and not _server_supports_flag(server_py, "--lookup"):
            raise ValueError("Installed Arcane bundle does not support --lookup; update the B70 runtime release.")

        cmd = [
            sys.executable,
            str(server_py),
            "--engine-bin", str(engine_bin),
            "--tokhelper", tok_arg,
            *_maybe_native_tokenizer_helper(engine_bin, server_py, tok_arg),
            "--on-card", str(on_card) if not WINDOWS and on_card.is_file() else "",
            "--model", str(Path(entry.local_path).resolve()),
            "--model-name", entry.id,
            "--card", str(cards[0]),
            "--ctx", str(eff_ctx),
            "--kv", kv_arg,
            "--host", opts.host,
            "--port", str(opts.port),
        ]
        # Older installed universal_server.py bundles (e.g. v0.9) do not accept --mode;
        # detect capability from the bundle script (defaulting true for empty test stubs when speed is requested).
        server_supports_mode = False
        if server_py.is_file():
            try:
                srv_txt = server_py.read_text(encoding="utf-8", errors="ignore")
                server_supports_mode = (
                    ('"--mode"' in srv_txt)
                    or ("'--mode'" in srv_txt)
                    or (srv_txt == "" and mode_arg == "speed")
                )
            except OSError:
                server_supports_mode = False
        if server_supports_mode:
            cmd.extend(["--mode", mode_arg])
        elif arch_low == "muse-glimmer" and mode_arg != "lossless":
            if opts.strict_quality:
                raise ValueError(f"Installed universal_server.py bundle does not support --mode {mode_arg}.")
            effective_quality = "lossless"
            fidelity_badge = "LOSSLESS | FP16 KV | Arcane Xe2"
            quality_warning = "Installed universal_server.py predates --mode. Muse will run lossless with FP16 KV."
        elif mode_arg == "speed":
            if opts.strict_quality:
                raise ValueError(
                    "Installed universal_server.py bundle does not support --mode speed (--strict-quality set); "
                    "upgrade to Arcane v1.1+."
                )
            effective_quality = "balanced"
            fidelity_badge = "BALANCED | Q8_0 KV -47% VRAM | Near-lossless (Arcane Xe2)"
            quality_warning = (
                "Installed universal_server.py bundle predates --mode speed; "
                "running at 'balanced' (Q8_0 KV)."
            )
        if len(replica_groups) > 1:
            cmd.extend(["--replicas", str(len(replica_groups)), "--replica-cards", ";".join(replica_groups)])
        elif len(cards) > 1:
            cmd.extend(["--cards", ",".join(map(str, cards))])
        if eff_dflash is not None:
            cmd.extend(["--dflash", eff_dflash])
            if opts.dflash_spec is not None:
                cmd.extend(["--dflash-spec", str(opts.dflash_spec)])
        elif eff_mtp is not None:
            cmd.extend(["--mtp", str(eff_mtp)])
        if mtp_weights_path is not None:
            preflight_mtp_weights_bundle(entry, engine_dir=engine_dir)
            cmd.extend(["--mtp-weights", mtp_weights_path])
        if ple_path is not None:
            if not _server_supports_flag(server_py, "--ple"):
                raise ValueError("Installed Arcane bundle does not support --ple; update the B70 runtime release.")
            cmd.extend(["--ple", ple_path])
        if lora_specs:
            if not _server_supports_flag(server_py, "--lora"):
                raise ValueError("Installed Arcane bundle does not support --lora; update the B70 runtime release.")
            for lora_spec in lora_specs:
                cmd.extend(["--lora", lora_spec])
        if opts.lookup is not None:
            cmd.extend(["--lookup", str(opts.lookup)])
        if opts.mtp_adaptive:
            cmd.append("--mtp-adaptive")
        if opts.mtp_tau is not None:
            cmd.extend(["--mtp-tau", str(opts.mtp_tau)])
        if opts.mtp_tau_cum is not None:
            cmd.extend(["--mtp-tau-cum", str(opts.mtp_tau_cum)])
        if eff_slots > 1:
            cmd.extend(["--slots", str(eff_slots)])
        if draft_path is not None:
            draft_slots_ok = (eff_slots == 1) or (
                single_card_per_replica and arch_low in ("gemma4", "qwen35", "qwen35moe")
            )
            if not draft_slots_ok:
                if arch_low in ("gemma4", "qwen35", "qwen35moe") and not single_card_per_replica:
                    raise ValueError(
                        f"{arch_low} --draft with --slots > 1 requires 1 card per replica "
                        f"(got {max(replica_widths)} cards, --slots {eff_slots})."
                    )
                raise ValueError(
                    f"--draft runs one sequence per replica (--slots 1); got {eff_slots} slots. "
                    "Use --profile single/long-ctx, or --slots 1."
                )
            if not _server_supports_flag(server_py, "--draft"):
                raise ValueError("Installed Arcane bundle does not support --draft; update the B70 runtime release.")
            cmd.extend(["--draft", draft_path])
            if muse_depth is not None:
                if not _server_supports_flag(server_py, "--spec"):
                    raise ValueError("Installed Arcane bundle does not support --spec. Update the B70 runtime.")
                cmd.extend(["--spec", str(muse_depth)])
            elif lfm_dspark_depth is not None:
                if not _server_supports_flag(server_py, "--spec"):
                    raise ValueError("Installed Arcane bundle does not support --spec. Update the B70 runtime.")
                cmd.extend(["--spec", str(lfm_dspark_depth)])
        if opts.use_omni:
            if not is_minicpmo55 and getattr(entry, "modality", "") != "omni":
                raise ValueError(f"--omni requires a native omni model (e.g. minicpm-o-5.5); got '{entry.id}'")
            if opts.use_vision is False:
                raise ValueError("--omni cannot be combined with --no-vision")
            if eff_slots != 1:
                raise ValueError(
                    f"--omni runs one sequence per replica (--slots 1); got {eff_slots} slots. "
                    "Use --profile single/long-ctx, or --slots 1."
                )
            omni_widths = [len(g.split(",")) for g in replica_groups] if replica_groups else [len(cards)]
            if any(w > 1 for w in omni_widths):
                raise ValueError(
                    "--omni runs on one card per replica (--card N); multi-card TP is not supported with --tts/--token2wav"
                )
            if (draft_path is not None or eff_dflash is not None or opts.dflash_spec is not None
                    or (eff_mtp is not None and eff_mtp > 0) or (opts.lookup is not None and opts.lookup > 0)):
                raise ValueError(
                    "--omni cannot be combined with --draft, --dflash, --dflash-spec, --mtp > 0 or --lookup > 0"
                )
        native_vision = arch_low in NATIVE_VISION_UNIVERSAL_ARCHS
        eff_vision_opts = replace(opts, use_vision=True) if opts.use_omni else opts
        if eff_vision_opts.use_vision is True and not native_vision:
            raise ValueError(
                "--vision requires a native multimodal model (Inkling-2, qwen35, qwen35moe, qwen4exp, gemma4, "
                "LFM2-VL or muse-glimmer); "
                f"got arch='{arch_low}' for '{entry.id}'. Use --vision-helper for text-only models."
            )
        projector = _vision_projector(
            entry,
            eff_vision_opts,
            eligible=native_vision and eff_slots == 1 and not (arch_low in LFM_DSPARK_ARCHS and draft_path is not None),
        )
        if projector:
            vision_slots_ok = (eff_slots == 1) or (single_card_per_replica and arch_low == "gemma4")
            if not vision_slots_ok:
                if arch_low == "gemma4" and not single_card_per_replica:
                    raise ValueError(
                        f"gemma4 --vision with --slots > 1 requires 1 card per replica "
                        f"(got {max(replica_widths)} cards, --slots {eff_slots})."
                    )
                raise ValueError(
                    f"--vision runs one sequence per replica (--slots 1); got {eff_slots} slots. "
                    "Use --profile single/long-ctx, or --slots 1 (with --replicas for parallel requests)."
                )
            if _server_supports_flag(server_py, "--vision"):
                cmd.extend(["--vision", str(projector.resolve())])
            elif eff_vision_opts.use_vision is True:
                raise ValueError(f"Installed Arcane bundle does not support --vision. {BUNDLE_UPGRADE}")
        if is_minicpmo55 and "--vision" in cmd:
            target_slices = 9 if opts.max_slice_nums is None else opts.max_slice_nums
            if _server_supports_flag(server_py, "--max-slice-nums"):
                cmd.extend(["--max-slice-nums", str(target_slices)])
            elif opts.max_slice_nums is not None:
                raise ValueError(
                    f"Installed universal_server.py does not support --max-slice-nums. {BUNDLE_UPGRADE}"
                )
        elif opts.max_slice_nums is not None:
            raise ValueError("--max-slice-nums requires MiniCPM-o 5.5 with native --vision enabled")

        omni_attached = False
        if opts.use_omni:
            sidecars = _minicpmo55_omni_sidecars(entry)
            missing_towers = [k for k in ("audio", "tts", "tts_projector", "token2wav") if sidecars[k] is None]
            if missing_towers:
                raise ValueError(
                    f"--omni for '{entry.id}' requires local {', '.join(missing_towers)} sidecars; "
                    f"run: b70 pull {entry.id} --omni"
                )
            for flag, key in (("--audio", "audio"), ("--tts", "tts"), ("--token2wav", "token2wav")):
                tower_path = sidecars[key]
                if tower_path is not None:
                    if not _server_supports_flag(server_py, flag):
                        raise ValueError(
                            f"Installed universal_server.py does not support {flag} for --omni. {BUNDLE_UPGRADE}"
                        )
                    cmd.extend([flag, str(tower_path)])
            omni_attached = True
        _preflight_universal_bundle(
            entry, engine_bin, server_py, vision="--vision" in cmd, video_audio=opts.video_audio,
            draft=draft_path is not None, muse_tp=muse_tp, omni=omni_attached,
        )
        p2p_opt = _validate_p2p_opt(opts.p2p)
        if p2p_opt is not None and _server_supports_flag(server_py, "--p2p"):
            cmd.extend(["--p2p", p2p_opt])

        env = build_sycl_env()
        bundled_lib = engine_dir / "lib"
        if bundled_lib.is_dir():
            add_runtime_path(env, bundled_lib)
        env["INK_LOCKS"] = str(get_locks_dir())
        if p2p_opt is not None:
            env["B70_TP_P2P"] = "0" if p2p_opt == "off" else "1"
        if opts.lookup is not None:
            env["B70_PROMPT_LOOKUP"] = str(opts.lookup)
        if mtp_weights_path is not None:
            env["B70_MTP_WEIGHTS"] = mtp_weights_path

        extra_lbl = []
        if eff_dflash is not None:
            label = f"dflash2={Path(eff_dflash).name}"
            extra_lbl.append(label)
            fidelity_badge += f" | {label}"
        elif eff_mtp is not None:
            extra_lbl.append(f"mtp={eff_mtp}{'+adaptive' if opts.mtp_adaptive else ''}")
        elif opts.mtp_adaptive:
            extra_lbl.append("mtp=adaptive")
        elif arch_low == "qwen4exp":
            extra_lbl.append("mtp=auto")
        if eff_slots > 1:
            extra_lbl.append(f"slots={eff_slots}")
        if draft_path is not None:
            extra_lbl.append(f"draft={Path(draft_path).name}")
        if muse_depth is not None:
            extra_lbl.append(f"spec={muse_depth}")
            fidelity_badge += f" | DFlash-2 k={muse_depth}"
        elif arch_low == "muse-glimmer" and draft_path is not None:
            if effective_quality == "lossless":
                extra_lbl.append("spec=3")
                fidelity_badge += " | DFlash-2 k=3"
            else:
                extra_lbl.append("spec=auto")
                fidelity_badge += " | DFlash-2 k=auto(6,3..7)"
        elif arch_low in LFM_DSPARK_ARCHS and draft_path is not None:
            if lfm_dspark_depth is not None:
                extra_lbl.append(f"spec={lfm_dspark_depth}")
                fidelity_badge += f" | DSpark k={lfm_dspark_depth}"
            else:
                fidelity_badge += " | DSpark"
        if ple_path is not None:
            extra_lbl.append(f"ple={Path(ple_path).name}")
        if lora_specs:
            extra_lbl.append(f"lora={len(lora_specs)}")
            lora_combos: list[str] = []
            if draft_path is not None or (eff_mtp is not None and eff_mtp > 0):
                lora_combos.append("--draft/--mtp (adapter shifts logits relative to an unadapted drafter; expect lower acceptance)")
            if eff_slots > 1:
                lora_combos.append(f"--slots {eff_slots} (verify adapter VRAM headroom and multi-slot behavior)")
            if lora_combos:
                quality_warning = _append_warning(
                    quality_warning,
                    "--lora combined with " + " and ".join(lora_combos),
                )
        if opts.lookup is not None and opts.lookup > 0:
            extra_lbl.append(f"lookup={opts.lookup}")
        if omni_attached:
            extra_lbl.append("omni")
        if is_minicpmo55 and "--vision" in cmd:
            extra_lbl.append(f"max_slice_nums={9 if opts.max_slice_nums is None else opts.max_slice_nums}")
        extra_s = (", " + ", ".join(extra_lbl)) if extra_lbl else ""

        num_replicas = max(1, len(replica_groups))
        if len(replica_groups) > 1:
            topology = f"{num_replicas}xB70 DP replicas ({';'.join(replica_groups)}, {entry.architecture}, kv={kv_arg}{extra_s})"
        elif len(cards) > 1:
            topology = f"{len(cards)}xB70 Xe2 native (cards {','.join(map(str, cards))}, TP={len(cards)}, {entry.architecture}, kv={kv_arg}{extra_s})"
        else:
            topology = f"1xB70 Xe2 native (card {cards[0]}, {entry.architecture}, kv={kv_arg}{extra_s})"
        hc_budget, hc_warn, hc_snap_env = evaluate_plan_host_cache_budget(
            num_replicas, env, arch=entry.architecture, kv=kv_arg, ctx=eff_ctx,
        )
        for sk, sv in hc_snap_env.items():
            if env.get(sk, "") == "":
                env[sk] = sv
        quality_warning = _append_warning(quality_warning, hc_warn)
        ctxk_cmd, ctxk_port = _plan_ctxkeeper(opts, entry.id)

        return LaunchPlan(
            model_id=entry.id,
            model_path=str(Path(entry.local_path).resolve()),
            backend=self.name,
            tier=1,
            effective_quality=effective_quality,
            requested_quality=opts.quality,
            fidelity_badge=fidelity_badge,
            quality_warning=quality_warning,
            profile=opts.profile,
            cards=cards,
            topology_label=topology,
            ctx=eff_ctx,
            concurrency=eff_slots * num_replicas,
            host=opts.host,
            port=opts.port,
            command=cmd,
            env=env,
            cwd=str(engine_dir),
            ctxkeeper_command=ctxk_cmd,
            ctxkeeper_port=ctxk_port,
            host_cache_budget=hc_budget,
            lora=list(lora_specs),
        )

    @staticmethod
    def _validate_muse_gpus(n: int | None) -> None:
        if n is not None and (type(n) is not int or n not in (1, 2, 4)):
            raise ValueError("Muse Glimmer needs 1, 2 or 4 cards")

    @staticmethod
    def _validate_deepseek41_selection(opts: LaunchOptions) -> None:
        if opts.gpus is not None and (type(opts.gpus) is not int or
                                      not DEEPSEEK41_MIN_CARDS <= opts.gpus <= DEEPSEEK41_MAX_CARDS):
            raise ValueError(f"deepseek41 requires --gpus 1..8 (got {opts.gpus!r})")
        if opts.cards is not None:
            cards = list(opts.cards)
            if opts.gpus is not None and len(cards) != opts.gpus:
                raise ValueError("deepseek41 --gpus must match the number of --cards")
            if (not DEEPSEEK41_MIN_CARDS <= len(cards) <= DEEPSEEK41_MAX_CARDS
                    or any(type(c) is not int or c < 0 for c in cards) or len(set(cards)) != len(cards)):
                raise ValueError("deepseek41 --cards requires 1..8 distinct non-negative card indices")

    @staticmethod
    def _deepseek41_cards(opts: LaunchOptions, free_cards: list[int]) -> list[int]:
        """Honor explicit EP sizes, otherwise use up to six free cards in detection order."""
        B70UniversalAdapter._validate_deepseek41_selection(opts)
        if opts.cards is not None:
            return list(opts.cards)
        need = opts.gpus or min(len(free_cards), DEEPSEEK41_EP_CARDS)
        if not need or len(free_cards) < need:
            raise RuntimeError(f"deepseek41 needs {need or 1} GPU(s), but only {len(free_cards)} free Intel Arc "
                               "B-series card(s) detected. Free more cards or pass explicit --cards.")
        return list(free_cards[:need])

    def _plan_deepseek41(
        self, entry: ModelEntry, opts: LaunchOptions, free_cards: list[int], draft_override: str | None,
        *, ple_override: str | None = None,
    ) -> LaunchPlan:
        """DeepSeek-V4.1-Flash uses 1..8 cards, one sequence and FP16 KV by default (or opt-in FP4 KV in balanced/speed).
        Use either DSpark (--spec 1..5, default 5) or prompt lookup (--lookup 1..5)."""
        name = "DeepSeek-V4.1-Flash (deepseek41)"
        if opts.kv not in (None, "f16", "fp4"):
            raise ValueError(f"{name} supports --kv f16 or --kv fp4 (got {opts.kv!r}); --kv q8_0 is not supported")
        if opts.kv == "fp4" and opts.quality == "lossless":
            raise ValueError(f"{name} --kv fp4 is lossy and requires --quality balanced or speed")
        if ple_override is None and opts.ple is not None:
            ple_override = validate_ple(entry, opts.ple, backend=self.name)
        if opts.dflash is not None or opts.dflash_spec is not None:
            raise ValueError(f"{name} has no DFlash-2 drafter; use --draft <dspark.gguf> and --spec 1..{DSPARK_SPEC_MAX}")
        if opts.mtp not in (None, 0) or opts.mtp_adaptive or opts.mtp_tau is not None or opts.mtp_tau_cum is not None:
            raise ValueError(f"{name} has no MTP head; its DSpark drafter depth is --spec 1..{DSPARK_SPEC_MAX} "
                             "(--spec 0 or --no-drafter runs the plain target)")
        _validate_lookup_opt(opts.lookup)
        if opts.lookup is not None and opts.lookup > DEEPSEEK41_LOOKUP_MAX:
            raise ValueError(f"--lookup for {name} must be 0..{DEEPSEEK41_LOOKUP_MAX} (got {opts.lookup})")
        use_lookup = opts.lookup is not None and opts.lookup > 0
        spec = opts.spec
        if spec is not None and (isinstance(spec, bool) or not isinstance(spec, int) or spec < 0):
            raise ValueError(f"Invalid --spec {spec!r}; expected 0 (plain target) or 1..{DSPARK_SPEC_MAX}")
        if use_lookup:
            if draft_override is not None:
                raise ValueError("--lookup and --draft are mutually exclusive (one drafter per sequence)")
            if spec is not None and spec > 0:
                raise ValueError("--lookup cannot be combined with --spec > 0 (DSpark depth); "
                                 "omit --spec or pass --spec 0 / --no-drafter")
        if spec == 0 and draft_override is not None:
            raise ValueError("--spec 0 runs the plain target but --draft names a DSpark drafter; pass only one")
        if opts.replicas != 1 or opts.replica_cards:
            raise ValueError(
                f"{name} runs on one expert-parallel engine (no --replicas/--replica-cards; "
                "one sequence per extra replica is not supported via replicas — use --slots 2..64 on a Wave-32+ bundle)."
            )
        if opts.slots is not None and (type(opts.slots) is not int or opts.slots < 1):
            raise ValueError(f"Invalid --slots {opts.slots!r}; expected 1..{DEEPSEEK41_CLI_MAX_SLOTS}")
        if opts.slots is not None:
            eff_slots = opts.slots
        elif opts.profile == "concurrent":
            if type(opts.concurrency) is not int or opts.concurrency < 1:
                raise ValueError(f"Invalid --concurrency {opts.concurrency!r}; expected 1..{DEEPSEEK41_CLI_MAX_SLOTS}")
            eff_slots = opts.concurrency
        else:
            eff_slots = 1
        if eff_slots > DEEPSEEK41_CLI_MAX_SLOTS:
            raise ValueError(
                f"{name} managed CLI supports --slots 1..{DEEPSEEK41_CLI_MAX_SLOTS} (got {eff_slots}); "
                f">{DEEPSEEK41_CLI_MAX_SLOTS} is not supported."
            )
        if eff_slots > 32 and os.environ.get("B70_DSV41_WIDE64") == "0":
            raise ValueError(
                f"{name} supports --slots 1..32 when B70_DSV41_WIDE64=0 (got {eff_slots}); "
                "unset B70_DSV41_WIDE64 or use --slots <= 32."
            )
        if eff_slots > 1:
            if use_lookup:
                raise ValueError(
                    f"{name} --lookup requires --slots 1 (got --slots {eff_slots}, --lookup {opts.lookup}); "
                    "omit --lookup or pass --lookup 0 for multi-slot serving."
                )
            if draft_override is not None:
                raise ValueError(
                    f"{name} --draft (DSpark) requires --slots 1 (got --slots {eff_slots}); "
                    "omit --draft for multi-slot plain-target serving."
                )
            if spec is not None and spec > 0:
                raise ValueError(
                    f"{name} --spec {spec} (DSpark) requires --slots 1 (got --slots {eff_slots}); "
                    "omit --spec or pass --spec 0 / --no-drafter for multi-slot serving."
                )
        if opts.use_vision is True:
            raise ValueError(f"--vision is not supported for {name} on b70_engine (text-only); use --vision-helper")
        cards = self._deepseek41_cards(opts, free_cards)
        if opts.moe_host_gb is not None:
            validate_moe_host_gb(opts.moe_host_gb)
        if opts.prefill_borrow is not None and type(opts.prefill_borrow) is not bool:
            raise ValueError("--prefill-borrow must be a boolean")
        offload_flags = deepseek41_flags(opts)
        if not entry.local_path:
            raise FileNotFoundError(f"Model file not installed locally for '{entry.id}'")
        model_path = str(Path(entry.local_path).resolve())
        ple_path: str | None = ple_override
        if ple_path is None:
            if entry.ple_path and Path(entry.ple_path).is_file():
                cand_ple = Path(entry.ple_path)
                ple_path = str(cand_ple.parent.resolve() / cand_ple.name)
            else:
                ple_path = find_dsv41_engram_ple(model_path)
        weight_shards: list[Path] = []
        weights = _weight_bytes(entry, [], shards_out=weight_shards, ple_path=ple_path)

        engine_dir = _universal_bundle(entry, opts)
        server_py = engine_dir / "serve" / "universal_server.py"
        engine_bin = universal_engine_binary(engine_dir)
        on_card = engine_dir / "scripts" / "on-card.sh"

        if eff_slots > 1:
            eng_slots = _deepseek41_engine_max_slots(engine_bin, engine_dir)
            srv_slots = _deepseek41_server_max_slots(server_py, engine_dir)
            if eff_slots > eng_slots or eff_slots > srv_slots:
                if eng_slots == 1 and srv_slots == 1:
                    raise ValueError(
                        f"Selected Arcane bundle (engine {engine_bin} and server {server_py}) supports only "
                        f"one sequence (--slots 1) for {name} (got {eff_slots}; the DeepSeek-V4.1 family supports "
                        f"up to {DEEPSEEK41_CLI_MAX_SLOTS} slots on a Wave-32+ bundle). {BUNDLE_UPGRADE}"
                    )
                if eff_slots > eng_slots and eff_slots > srv_slots:
                    raise ValueError(
                        f"Selected Arcane bundle (engine {engine_bin}: max {eng_slots} slots; server {server_py}: "
                        f"max {srv_slots} slots) cannot run {name} with --slots {eff_slots} (family supports up to "
                        f"{DEEPSEEK41_CLI_MAX_SLOTS} slots on a Wave-32+ bundle). {BUNDLE_UPGRADE}"
                    )
                if eff_slots > eng_slots:
                    raise ValueError(
                        f"Selected Arcane engine ({engine_bin}) supports at most {eng_slots} slot(s) for {name} "
                        f"(got {eff_slots}; server {server_py} advertises up to {srv_slots}, never inferring native "
                        f"support from wrapper alone). {BUNDLE_UPGRADE}"
                    )
                raise ValueError(
                    f"Selected Arcane server ({server_py}) supports at most {srv_slots} slot(s) for {name} "
                    f"(got {eff_slots}; engine {engine_bin} supports up to {eng_slots}). {BUNDLE_UPGRADE}"
                )

        if len(cards) != DEEPSEEK41_EP_CARDS and not _deepseek41_engine_supports_multi_ep(engine_bin):
            raise ValueError("The bundled engine predates deepseek41 multi-card (EP != 6) support. "
                             "Use six cards or update to a Wave-22U+ bundle.")
        if len(cards) != DEEPSEEK41_EP_CARDS and not _deepseek41_server_supports_ep(server_py, len(cards)):
            raise ValueError(f"The installed universal_server.py does not support deepseek41 EP={len(cards)}. "
                             "Use six cards or update to a matching Wave-22U+ bundle.")
        if opts.embed_host or opts.moe_host_gb is not None:
            if not _deepseek41_engine_supports_offload_flags(engine_bin):
                raise ValueError("The bundled engine predates deepseek41 --embed-host / --moe-host-gb support. "
                                 "Update to a Wave-22U+ bundle.")
            for flag, requested in (("--embed-host", opts.embed_host), ("--moe-host-gb", opts.moe_host_gb is not None)):
                if requested and not _server_supports_flag(server_py, flag):
                    raise ValueError(f"The installed universal_server.py does not support {flag}. "
                                     "Update to a Wave-22U+ bundle.")
        for flag, requested in (
            ("--xeh", opts.xeh is not None),
            ("--prefill-borrow" if opts.prefill_borrow else "--no-prefill-borrow", opts.prefill_borrow is not None),
        ):
            if requested:
                if not _deepseek41_engine_supports(engine_bin, required=flag.encode(), allow_standin=False):
                    raise ValueError(f"The bundled engine predates deepseek41 {flag} support. "
                                     "Update to a Wave-22V+ bundle.")
                if not _server_supports_flag(server_py, flag):
                    raise ValueError(f"The installed universal_server.py does not support {flag}. "
                                     "Update to a Wave-22V+ bundle.")

        if use_lookup and not _server_supports_flag(server_py, "--lookup"):
            raise ValueError("Installed Arcane bundle does not support --lookup; update the B70 runtime release.")
        if use_lookup:
            eng_ok = _deepseek41_engine_supports_lookup(engine_bin)
            srv_ok = _deepseek41_server_supports_lookup(server_py)
            if not eng_ok or not srv_ok:
                missing_parts = []
                if not eng_ok:
                    missing_parts.append(f"engine ({engine_bin})")
                if not srv_ok:
                    missing_parts.append(f"server ({server_py})")
                raise ValueError(
                    f"Selected Arcane bundle {' and '.join(missing_parts)} predates DeepSeek-V4.1 prompt lookup "
                    f"(--lookup 1..{DEEPSEEK41_LOOKUP_MAX}); point B70_ENGINE_DIR at a matching Wave-21X+ source "
                    "bundle or update the B70 runtime release."
                )

        # DeepSeek keeps FP16 KV even in Speed. A bundle may predate either mode.
        quality_warning: str | None = None
        warnings: list[str] = []
        if len(cards) < DEEPSEEK41_EP_CARDS:
            warnings.append(f"EP={len(cards)} uses 3-tier expert offload across VRAM, host RAM and NVMe. "
                            "Set the host RAM budget with --moe-host-gb auto|GiB.")
        if len(cards) in (2, 4):
            mem_total_gib, mem_avail_gib = read_mem_gib()
            if 0 < mem_total_gib <= 24.0:
                warnings.append(
                    f"Low host RAM for DeepSeek-V4.1 {len(cards)}-card offload "
                    f"(MemTotal={mem_total_gib:.1f} GiB, MemAvailable={mem_avail_gib:.1f} GiB): "
                    "--moe-host-gb auto caps Tier-1 host RAM at <= 2 GiB minus per-rank bounce buffers "
                    "(so Tier-1 can drop to 0 GiB on 4-card offload) and spills experts to NVMe. "
                    "Avoid large manual --moe-host-gb values on 16 GiB RAM hosts (host OOM risk); "
                    "prefer --moe-host-gb auto or a small budget."
                )
        effective_quality = opts.quality
        has_mode = _server_supports_flag(server_py, "--mode")
        kv_value = opts.kv or "f16"
        kv_badge = "FP4 KV" if kv_value == "fp4" else "FP16 KV"
        if opts.quality != "lossless":
            missing = None
            if not has_mode:
                missing = "the installed universal_server.py predates --mode"
                effective_quality = "lossless"
            elif opts.quality == "speed":
                if not deepseek41_engine_supports_speed(engine_bin):
                    missing = f"the bundled engine ({engine_bin.name}) predates deepseek41 --mode speed (Wave-21T)"
                elif not _deepseek41_server_supports_speed(server_py):
                    missing = "the installed universal_server.py predates deepseek41 --mode speed"
                if missing:
                    effective_quality = "balanced"
            if effective_quality == "balanced" and not deepseek41_engine_supports_balanced(engine_bin):
                missing = f"the bundled engine ({engine_bin.name}) predates deepseek41 --mode balanced (Wave-18H)"
                effective_quality = "lossless"
            if missing:
                if opts.strict_quality:
                    raise ValueError(f"Engine 'b70-universal' cannot run {name} at --quality {opts.quality}: {missing} "
                                     "(--strict-quality set).")
                warnings.append(f"{missing}; falling back honestly to '{effective_quality}' ({kv_badge}).")
        if opts.kv == "fp4" and effective_quality not in ("balanced", "speed"):
            raise ValueError(f"{name} --kv fp4 requires effective --quality balanced or speed (got {effective_quality}); "
                             "refusing silent KV-format fallback")
        if opts.kv == "fp4":
            if not _deepseek41_engine_supports_fp4(engine_bin):
                raise ValueError(f"the bundled engine ({engine_bin.name}) predates deepseek41 --kv fp4 (Wave-31)")
            if not _deepseek41_server_supports_fp4(server_py):
                raise ValueError("the installed universal_server.py predates deepseek41 --kv fp4 (Wave-31)")

        if opts.profile == "concurrent":
            eff_ctx = opts.ctx if opts.ctx is not None else opts.ctx_per_session
        else:
            default_ctx = {"single": 8192, "long-ctx": 32768}[opts.profile]
            eff_ctx = opts.ctx or default_ctx
        if eff_slots > 1:
            _check_dsv41_multislot_vram_budget(
                entry, opts, cards, eff_ctx, eff_slots, kv_value, weights, weight_shards
            )

        # DSpark: an explicit --draft wins; otherwise the dspark-*.gguf beside the model or one folder up.
        # Multi-slot DeepSeek-V4.1 runs the plain target (explicit --draft/--spec > 0 already rejected above).
        draft_path: str | None = None
        if eff_slots > 1:
            if opts.use_drafter and spec != 0:
                auto_dspark = (
                    entry.drafter_path
                    if (entry.drafter_path and "dspark" in Path(entry.drafter_path).name.lower()
                        and Path(entry.drafter_path).is_file())
                    else find_dspark_drafter(model_path)
                )
                if auto_dspark:
                    warnings.append(
                        f"Multi-slot DeepSeek-V4.1 (--slots {eff_slots}) runs the plain target "
                        "(auto-DSpark disabled; DSpark requires --slots 1)."
                    )
        elif draft_override is not None:
            draft_path = draft_override
        elif not use_lookup and opts.use_drafter and spec != 0:
            if entry.drafter_path and "dspark" in Path(entry.drafter_path).name.lower() \
                    and Path(entry.drafter_path).is_file():
                draft_path = str(Path(entry.drafter_path).resolve())
            else:
                found = find_dspark_drafter(model_path)
                draft_path = str(Path(found).resolve()) if found else None
        streamed_dspark = (draft_path is not None and effective_quality == "lossless"
                           and _dsv41_may_stream_1214(entry, opts, len(cards), weights, cards=cards))
        if streamed_dspark:
            if draft_override is None and spec is None:
                draft_path = None
                warnings.insert(0, _DSPARK_STREAM_DEFAULT)
            else:
                warnings.insert(0, f"Experimental. {_DSPARK_STREAM_WARNING} "
                                   "Omit --draft and use --spec 0 to run the target alone.")
        if spec is not None and spec > 0 and draft_path is None:
            if not opts.use_drafter:
                raise ValueError(f"--spec {spec} sets the DSpark depth but --no-drafter disables it; pass only one")
            raise FileNotFoundError(
                f"--spec {spec} needs the DSpark drafter (dspark-DeepSeek-V4.1-*.gguf) beside the model or one folder "
                f"up; run 'b70 pull {entry.id}' or pass --draft <dspark.gguf>"
            )
        eff_spec: int | None = None
        if draft_path is not None:
            requested = DSPARK_SPEC_DEFAULT if spec is None else spec
            eff_spec = max(1, min(DSPARK_SPEC_MAX, requested))
            if eff_spec != requested:
                warnings.append(f"DSpark depth --spec {requested} clamped to {eff_spec} (deepseek41 range "
                                f"1..{DSPARK_SPEC_MAX}).")
            for flag in ("--draft", "--spec"):
                if not _server_supports_flag(server_py, flag):
                    raise ValueError(f"Installed Arcane bundle does not support {flag}; update the B70 runtime release.")

        cmd = [
            sys.executable,
            str(server_py),
            "--engine-bin", str(engine_bin),
            # The GGUF's own tokenizer runs natively in b70_engine (the legacy tokhelper is Inkling-2 only).
            "--tokhelper", "native",
            *_maybe_native_tokenizer_helper(engine_bin, server_py, "native"),
            "--on-card", str(on_card) if not WINDOWS and on_card.is_file() else "",
            "--model", model_path,
            "--model-name", entry.id,
            "--card", str(cards[0]),
            "--cards", ",".join(map(str, cards)),
            "--ctx", str(eff_ctx),
            "--kv", kv_value,
            "--host", opts.host,
            "--port", str(opts.port),
        ]
        if has_mode:
            cmd.extend(["--mode", effective_quality])
        if eff_slots > 1:
            cmd.extend(["--slots", str(eff_slots)])
        cmd.extend(offload_flags)
        if ple_path is not None:
            if not _server_supports_flag(server_py, "--ple"):
                raise ValueError("Installed Arcane bundle does not support --ple; update the B70 runtime release.")
            cmd.extend(["--ple", ple_path])
        if draft_path is not None:
            cmd.extend(["--draft", draft_path, "--spec", str(eff_spec)])
        if opts.lookup is not None and _server_supports_flag(server_py, "--lookup"):
            cmd.extend(["--lookup", str(opts.lookup)])
        _preflight_universal_bundle(entry, engine_bin, server_py, vision=False, video_audio=opts.video_audio,
                                    draft=draft_path is not None)
        p2p_opt = _validate_p2p_opt(opts.p2p)
        if p2p_opt is not None and _server_supports_flag(server_py, "--p2p"):
            cmd.extend(["--p2p", p2p_opt])

        env = build_sycl_env()
        bundled_lib = engine_dir / "lib"
        if bundled_lib.is_dir():
            add_runtime_path(env, bundled_lib)
        env["INK_LOCKS"] = str(get_locks_dir())
        if p2p_opt is not None:
            env["B70_TP_P2P"] = "0" if p2p_opt == "off" else "1"
        if opts.lookup is not None:
            env["B70_PROMPT_LOOKUP"] = str(opts.lookup)

        # The drafter file name (e.g. ...-Q8_0.gguf) stays in the topology label so the badge never suggests Q8_0 KV.
        if use_lookup:
            drafter_label = f"Lookup k={opts.lookup}"
        else:
            drafter_label = f"DSpark k={eff_spec}" if draft_path else "plain"
        n = len(cards)
        if streamed_dspark and draft_path:
            fidelity_badge = f"EXPERIMENTAL | FP16 KV | can change tokens | {drafter_label} | {n}xB70 EP={n}"
        elif effective_quality == "lossless":
            fidelity_badge = f"LOSSLESS | FP16 KV | IEEE strict (Arcane Xe2) | {drafter_label} | {n}xB70 EP={n}"
        elif effective_quality == "speed":
            fidelity_badge = (f"SPEED | {kv_badge} | MoE top-k (can change tokens) | {drafter_label} | "
                              f"{n}xB70 EP={n}")
        else:
            fidelity_badge = (f"BALANCED | {kv_badge} | XMX dense prefill (can change tokens) | {drafter_label} | "
                              f"{n}xB70 EP={n}")
        extra = (f", lookup={opts.lookup}" if use_lookup
                 else (f", draft={Path(draft_path).name}, spec={eff_spec}" if draft_path else ""))
        if eff_slots > 1:
            extra = f", slots={eff_slots}" + extra
        if ple_path is not None:
            extra += f", ple={Path(ple_path).name}"
        topology = (f"{n}xB70 Xe2 native (cards {','.join(map(str, cards))}, EP={n}, {entry.architecture}, kv={kv_value}"
                    f"{extra})")
        if warnings:
            quality_warning = " ".join(warnings)
        hc_budget, hc_warn, _ = evaluate_plan_host_cache_budget(
            1, env, arch=DEEPSEEK41_ARCH, kv=kv_value, ctx=eff_ctx, ep_ranks=n,
        )
        quality_warning = _append_warning(quality_warning, hc_warn)
        ctxk_cmd, ctxk_port = _plan_ctxkeeper(opts, entry.id)
        return LaunchPlan(
            model_id=entry.id,
            model_path=model_path,
            backend=self.name,
            tier=1,
            effective_quality=effective_quality,
            requested_quality=opts.quality,
            fidelity_badge=fidelity_badge,
            quality_warning=quality_warning,
            profile=opts.profile,
            cards=cards,
            topology_label=topology,
            ctx=eff_ctx,
            concurrency=eff_slots,
            host=opts.host,
            port=opts.port,
            command=cmd,
            env=env,
            cwd=str(engine_dir),
            ctxkeeper_command=ctxk_cmd,
            ctxkeeper_port=ctxk_port,
            host_cache_budget=hc_budget,
        )


class LlamaServerAdapter:
    """Tier-2 universal fallback adapter for any arbitrary GGUF via llama-server."""

    name = "llama-server"

    @staticmethod
    def supports(entry: ModelEntry) -> int:
        return 10

    def plan(self, entry: ModelEntry, opts: LaunchOptions, free_cards: list[int]) -> LaunchPlan:
        if resolve_effective_lora_specs(entry, explicit_lora=opts.lora, use_lora=opts.use_lora, require_exists=False):
            raise ValueError("--lora requires a qwen35 or qwen35moe model on b70-universal")
        if opts.dflash is not None or opts.dflash_spec is not None:
            raise ValueError("--dflash and --dflash-spec require Qwen4 on b70-universal, unavailable on llama-server")
        validate_mtp_weights(entry, opts.mtp_weights, backend=self.name)
        validate_ple(entry, opts.ple, backend=self.name)
        if opts.lookup not in (None, 0):
            raise ValueError(f"--lookup (prompt lookup) needs the b70-universal engine; '{self.name}' does not support it")
        if opts.quality not in VALID_QUALITIES:
            raise ValueError(f"Invalid --quality '{opts.quality}'. Choose from: {', '.join(VALID_QUALITIES)}")
        if opts.profile not in VALID_PROFILES:
            raise ValueError(f"Invalid --profile '{opts.profile}'. Choose from: {', '.join(VALID_PROFILES)}")
        if not entry.local_path or not Path(entry.local_path).is_file():
            raise FileNotFoundError(f"Model file not installed locally for '{entry.id}'")
        if opts.draft is not None:
            # Never drop an explicitly requested drafter silently.
            raise ValueError("--draft requires a native Arcane backend (Inkling-2, Gemma-4, Qwen3.5/3.8 or "
                             f"DeepSeek-V4.1); '{entry.id}' runs on the llama-server fallback")
        if opts.spec is not None:
            raise ValueError(f"--spec (DeepSeek-V4.1 DSpark depth) needs the native b70_engine; '{entry.id}' runs on "
                             "the llama-server fallback")

        llama_bin = find_llama_server()
        if not llama_bin:
            raise RuntimeError(
                "Tier-2 fallback requires 'llama-server' on $PATH or $B70_LLAMA_SERVER.\n"
                "Install llama.cpp (SYCL/Vulkan/CPU) and put llama-server on $PATH."
            )

        # Quality -> KV cache quantization on llama-server
        kv_map = {
            "lossless": ("f16", "f16", "LOSSLESS | FP16 KV (llama-server)"),
            "balanced": ("q8_0", "q8_0", "BALANCED | Q8_0 KV (llama-server)"),
            "speed": ("q4_0", "q4_0", "SPEED | Q4_0 KV (llama-server)"),
        }
        ctk, ctv, fidelity_badge = kv_map[opts.quality]

        cards = select_cards(opts, free_cards, opts.profile, opts.ctx)
        if opts.profile == "concurrent":
            parallel = max(1, opts.concurrency)
            ctx_total = opts.ctx or (parallel * opts.ctx_per_session)
            eff_conc = parallel
        elif opts.profile == "long-ctx":
            parallel = 1
            ctx_total = opts.ctx or 65536
            eff_conc = 1
        else:
            parallel = 1
            ctx_total = opts.ctx or 8192
            eff_conc = 1

        # Detect whether llama_bin is a SYCL/GPU build or CPU-only build
        is_container_sycl = "gemma4-record-container" in llama_bin
        gpu_layers = "99" if is_container_sycl else "0"
        cmd = [
            llama_bin,
            "-m", str(Path(entry.local_path).resolve()),
            "--alias", entry.id,
            "--host", opts.host,
            "--port", str(opts.port),
            "-c", str(ctx_total),
            "-np", str(parallel),
            "-ngl", gpu_layers,
            "-ctk", ctk,
            "-ctv", ctv,
            "--jinja",
        ]
        if opts.quality != "lossless":
            cmd.extend(["-fa", "on"])

        env = build_sycl_env()
        if is_container_sycl and cards:
            env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{cards[0]}"

        topology = f"llama-server ({'SYCL GPU card ' + str(cards[0]) if is_container_sycl else 'CPU universal'}, c={eff_conc})"
        ctxk_cmd, ctxk_port = _plan_ctxkeeper(opts, entry.id)

        return LaunchPlan(
            model_id=entry.id,
            model_path=str(Path(entry.local_path).resolve()),
            backend=self.name,
            tier=2,
            effective_quality=opts.quality,
            requested_quality=opts.quality,
            fidelity_badge=fidelity_badge,
            quality_warning=None,
            profile=opts.profile,
            cards=cards if is_container_sycl else [],
            topology_label=topology,
            ctx=ctx_total,
            concurrency=eff_conc,
            host=opts.host,
            port=opts.port,
            command=cmd,
            env=env,
            cwd=str(Path(entry.local_path).resolve().parent),
            ctxkeeper_command=ctxk_cmd,
            ctxkeeper_port=ctxk_port,
        )


def _plan_ctxkeeper(opts: LaunchOptions, model_id: str) -> tuple[list[str] | None, int | None]:
    if not opts.ctxkeeper:
        return None, None
    ck_path = find_ctxkeeper()
    if not ck_path:
        raise RuntimeError(
            "--ctxkeeper requested, but ctxkeeper.py was not found. "
            "Set B70_CTXKEEPER=/path/to/ctxkeeper.py or install ctxkeeper."
        )
    ck_port = opts.ctxkeeper_port or (opts.port + 100)
    upstream = f"http://127.0.0.1:{opts.port}"
    state_dir = get_b70_home() / "ctxkeeper" / model_id
    state_dir.mkdir(parents=True, exist_ok=True)
    if ck_path.endswith(".py"):
        cmd = [
            sys.executable,
            ck_path,
            "--upstream", upstream,
            "--host", opts.host,
            "--port", str(ck_port),
            "--budget", str(opts.ctxkeeper_budget),
            "--recipe", opts.ctxkeeper_recipe,
            "--state-dir", str(state_dir),
        ]
    else:
        cmd = [
            ck_path,
            "--upstream", upstream,
            "--host", opts.host,
            "--port", str(ck_port),
            "--budget", str(opts.ctxkeeper_budget),
            "--recipe", opts.ctxkeeper_recipe,
            "--state-dir", str(state_dir),
        ]
    return cmd, ck_port


ADAPTERS = (Inkling2Adapter(), B70UniversalAdapter(), LlamaServerAdapter())


def _select_adapter(entry: ModelEntry) -> Inkling2Adapter | B70UniversalAdapter | LlamaServerAdapter:
    best = max(ADAPTERS, key=lambda a: a.supports(entry))
    if best.supports(entry) <= 0:
        raise RuntimeError(f"No backend adapter supports model '{entry.id}' ({entry.architecture})")
    return best


# Offline, single-sequence estimates. The normal adapters may install a bundle,
# inspect an executable or write a launch configuration, so info never calls plan().
_GIB = 1024**3
_GGUF_DIMENSIONS = {
    "context_length": "max_position_embeddings", "block_count": "num_hidden_layers",
    "embedding_length": "hidden_size", "attention.head_count": "num_attention_heads",
    "attention.head_count_kv": "num_key_value_heads", "attention.key_length": "head_dim",
    "attention.value_length": "value_dim", "attention.key_length_swa": "key_swa",
    "attention.value_length_swa": "value_swa", "attention.sliding_window": "sliding_window",
    "attention.sliding_window_pattern": "sliding_pattern", "attention.shared_kv_layers": "shared_kv",
    "attention.recurrent_layers": "recurrent", "full_attention_interval": "full_attention_interval",
    "attention.kv_lora_rank": "kv_lora_rank", "rope.dimension_count": "rope_dim",
    "nextn_predict_layers": "nextn",
}


def _info_metadata(path: Path) -> dict[str, Any]:
    """Read only the text configuration or GGUF dimensions (including per-layer arrays)."""
    if path.is_dir():
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return {**cfg, **(cfg.get("text_config") or {})}
    dims = {}
    with path.open("rb") as f:
        if gguf._read_exact(f, 4) != gguf.GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        _, _, count = struct.unpack("<IQQ", gguf._read_exact(f, 20))
        for _ in range(count):
            key = gguf._read_str(f).decode("utf-8", errors="replace")
            kind, = struct.unpack("<I", gguf._read_exact(f, 4))
            field_name = _GGUF_DIMENSIONS.get(key.partition(".")[2])
            if field_name:
                dims[field_name] = gguf._read_value(f, kind)
            else:
                gguf._skip_value(f, kind)
    return dims


def _catalog_dimensions(model_id: str) -> dict[str, Any]:
    """Known text layouts when only a catalog ID is available. Local headers take priority."""
    if model_id == "muse-glimmer-1.5-30b":
        return dict(num_hidden_layers=52, num_key_value_heads=2, head_dim=128, max_position_embeddings=1048576,
                    sliding_window=2048, sliding_pattern=([True] * 3 + [False]) * 13)
    if model_id == "inkling-2-mini":
        return dict(num_hidden_layers=48, num_key_value_heads=8, head_dim=128,
                    sliding_window=1024, sliding_pattern=([True] * 5 + [False]) * 8)
    if model_id == "gemma-4-26b-a4b":
        return dict(num_hidden_layers=30, num_key_value_heads=([8] * 5 + [2]) * 5, head_dim=512,
                    sliding_window=1024, sliding_pattern=([True] * 5 + [False]) * 5, key_swa=256)
    if model_id in ("glm-4.7-flash-ud-q4-k-xl", "deepseek-coder-v2-lite-q4-k-m"):
        return dict(num_hidden_layers=47 if model_id.startswith("glm") else 28, kv_lora_rank=512, rope_dim=64)
    if model_id == "lfm2-vl-1.6b":
        return dict(num_hidden_layers=6, num_key_value_heads=8, head_dim=64)  # six attention layers
    if model_id in ("qwen4-35b-a3b", "ornith-1.5-35b-a3b-q4-k-m"):
        return dict(num_hidden_layers=41, num_key_value_heads=2, head_dim=256, full_attention_interval=4, nextn=1)
    if model_id in ("qwen3.8-27b-q4km", "qwen3.8-27b-q8", "qwen3.5-4b", "qwen3.5-9b", "ajax-9b", "ajax-9b-q8"):
        return dict(num_hidden_layers=32 if model_id in ("qwen3.5-4b", "qwen3.5-9b", "ajax-9b", "ajax-9b-q8") else 64,
                    num_key_value_heads=4, head_dim=256, full_attention_interval=4)
    return {}


def _split_shards(path: Path) -> list[Path]:
    """Every shard of a split GGUF (``-0000i-of-0000n``) in order; a single-file GGUF is its own list."""
    split = gguf._SPLIT_SHARD_RE.search(path.name)
    if not split:
        return [path]
    count = int(split[2])
    return [path.with_name(f"{path.name[:split.start()]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def _weight_bytes(
    entry: ModelEntry, notes: list[str], *, shards_out: list[Path] | None = None, ple_path: str | None = None,
) -> int | None:
    if not entry.local_path:
        files = [s for s in entry.files if s.role in ("main", "shard")]
        if files and all(s.bytes_size for s in files):
            return sum(s.bytes_size for s in files)
        return entry.size_bytes or None
    if ple_path is None:
        ple_path = entry.ple_path
    path = Path(entry.local_path)
    if path.is_dir():
        return entry.size_bytes or None  # catalog validated the index and summed the shards
    if not gguf._SPLIT_SHARD_RE.search(path.name):
        if shards_out is not None and path.is_file():
            shards_out.append(path)
        return entry.size_bytes or path.stat().st_size
    total = 0
    shards = _split_shards(path)
    count = len(shards)
    backbone_names = {s.filename for s in entry.files if s.role in ("main", "shard") and not s.is_embedding}
    valid_ple = bool(ple_path and _ple_has_engram_table(Path(ple_path), arch=entry.architecture))
    replaced_by_ple = False
    for i, shard in enumerate(shards, start=1):
        if not shard.is_file():
            is_expected_engram_slot = (
                i > 1
                and shard.name not in backbone_names
                and (i == (8 if count == 9 else count) or (count == 7 and i == 3 and "gsq" in path.name.lower()))
            )
            if (
                entry.architecture in ("qwen4exp", DEEPSEEK41_ARCH)
                and is_expected_engram_slot
                and valid_ple
                and not replaced_by_ple
            ):
                replaced_by_ple = True
                what = "NVMe Engram sidecar" if entry.architecture == DEEPSEEK41_ARCH else "streamed embedding sidecar"
                notes.append(
                    f"Excluded {what} {Path(ple_path).name} (replaces {shard.name}) from weight VRAM."
                )
                continue
            if entry.architecture == DEEPSEEK41_ARCH and is_expected_engram_slot and not valid_ple:
                raise FileNotFoundError(
                    f"Incomplete GGUF checkpoint, missing {shard.name} (and no --ple Engram sidecar found)"
                )
            raise FileNotFoundError(f"Incomplete GGUF checkpoint, missing {shard.name}")
        # Qwen4 can keep the entire n-gram embedding in its own streamed shard; DeepSeek-V4.1 keeps its Engram
        # table (the same tensor name) in shard 6, memory-mapped from NVMe.
        if entry.architecture in ("qwen4exp", DEEPSEEK41_ARCH) and i > 1:
            with closing(_gguf_tensor_info(shard)) as tensors:
                first = next(tensors, None)
                if first and first[0] == b"per_layer_token_embd.weight" and next(tensors, None) is None:
                    what = "NVMe Engram" if entry.architecture == DEEPSEEK41_ARCH else "streamed embedding"
                    notes.append(f"Excluded {what} shard {shard.name} from weight VRAM.")
                    continue
        if shards_out is not None:
            shards_out.append(shard)
        total += shard.stat().st_size
    return total or None


# DeepSeek-V4.1 EP=6 memory per logical rank (#408). Count-only mirrors of the native placement: only GGUF headers are
# read, never weight data, and no GPU is touched.
#   Target: arcane/src/models/deepseek41_graph.hpp load_card / load_block / Loader, the byte plan its preflight prints
#   as "weights". Each rank holds 64 of the 384 experts of every block (identity and per-block placement alike), the
#   attention, shared-expert, compressor and indexer weights of the blocks it owns (dsv41_ep::block_owner),
#   token_embd on rank 4 and output + output_norm on rank 5. Projections count their stored bytes; norms, routers,
#   compressor and indexer tensors are widened to F32 even when the file stores BF16. No per-allocation rounding.
#   DSpark: arcane/src/models/deepseek41_dspark.hpp plan / estimate_vram_bytes. Each rank holds its 22/22/21/21/21/21
#   slice of the 128 MXFP4 experts of all three stages; every other tensor and the block scratch live on rank 5. Each
#   allocation rounds up to 256 bytes, injected rows default to 128 and every rank adds 4 MiB of slack.
# Neither covers the target's runtime buffers, compressed KV cache or exchange region.
_GGML_F32, _GGML_Q8_0, _GGML_BF16, _GGML_MXFP4 = 0, 8, 30, 39
_GGML_BLOCKS = {  # type: (elements, bytes) per block, arcane/include/loaders/gguf.hpp
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 39: (32, 17), 40: (64, 36), 42: (64, 18), 43: (32, 33),
}
_DSV41_DENSE_TYPES = frozenset({0, 1, 2, 6, 8, 10, 11, 12, 13, 14, 20, 21, 23, 30, 39})
_DSV41_EXPERT_TYPES = frozenset({0, 1, 2, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39})
_DSV41_EMBED_TYPES = _DSV41_EXPERT_TYPES
_DSV41_BLOCK_OWNER = (0,) * 8 + (1,) * 6 + (2,) * 6 + (3,) * 8 + (4,) * 4 + (5,) * 8  # dsv41_ep::block_owner
_DSV41_EMBD_RANK, _DSV41_HEAD_RANK = 4, 5   # dsv41_ep::kEmbdOwnerRank / kHeadOwnerRank
_DSV41_KV_SOURCES = (2, 8, 14, 20)
_DSV41_INDEXER_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
_DSV41_ENGRAM_BLOCKS = (1, 14)
_DSPARK_RANK_EXPERTS = (22, 22, 21, 21, 21, 21)  # deepseek41_dspark_core.hpp kRankExperts


def _gguf_tables(paths: list[Path], keys: frozenset[str]) -> tuple[dict[str, Any], dict[str, tuple]]:
    """Read GGUF headers only: the requested metadata of the first file and the merged tensor table of all of them,
    name -> (shape, type, stored bytes or None for a type this planner does not size, data lies inside its file)."""
    meta: dict[str, Any] = {}
    tensors: dict[str, tuple] = {}
    for n, path in enumerate(paths):
        size = path.stat().st_size
        align, table = 32, []
        with path.open("rb") as f:
            if gguf._read_exact(f, 4) != gguf.GGUF_MAGIC:
                raise ValueError(f"{path.name} is not a GGUF file")
            _, n_tensors, n_kv = struct.unpack("<IQQ", gguf._read_exact(f, 20))
            for _ in range(n_kv):
                key = gguf._read_str(f).decode("utf-8", errors="replace")
                kind, = struct.unpack("<I", gguf._read_exact(f, 4))
                if key == "general.alignment" or (n == 0 and key in keys):
                    value = gguf._read_value(f, kind)
                    if key == "general.alignment" and type(value) is int and value > 0:
                        align = value
                    if n == 0 and key in keys:
                        meta[key] = value
                else:
                    gguf._skip_value(f, kind)
            for _ in range(n_tensors):
                name = gguf._read_str(f).decode("utf-8", errors="replace")
                n_dims, = struct.unpack("<I", gguf._read_exact(f, 4))
                if not 1 <= n_dims <= 4:
                    raise ValueError(f"{path.name}: {name} has {n_dims} dimensions")
                shape = struct.unpack(f"<{n_dims}Q", gguf._read_exact(f, 8 * n_dims))
                kind, offset = struct.unpack("<IQ", gguf._read_exact(f, 12))
                table.append((name, shape, kind, offset))
            data = -(-f.tell() // align) * align
        for name, shape, kind, offset in table:
            if name in tensors:
                raise ValueError(f"duplicate tensor {name}")
            elems, block = _GGML_BLOCKS.get(kind, (0, 0))
            nbytes = shape[0] // elems * block * math.prod(shape[1:]) if elems and shape[0] % elems == 0 else None
            tensors[name] = (shape, kind, nbytes, nbytes is not None and data + offset + nbytes <= size)
    return meta, tensors


def _mapped_tensor(tensors: dict[str, tuple], name: str) -> tuple[tuple[int, ...], int, int]:
    try:
        shape, kind, nbytes, inside = tensors[name]
    except KeyError:
        raise ValueError(f"missing tensor {name}") from None
    if nbytes is None:
        raise ValueError(f"{name} has unsupported GGML type {kind}")
    if not inside:
        raise ValueError(f"{name} extends past the end of its file (header-only or incomplete download)")
    return shape, kind, nbytes


def _dsv41_target_rank_bytes(paths: list[Path]) -> list[int]:
    """Weight bytes on logical ranks 0..5 as DeepSeek41Graph::load_card counts them for its preflight."""
    p = f"{DEEPSEEK41_ARCH}."
    meta, tensors = _gguf_tables(paths, frozenset({
        "general.architecture", p + "block_count", p + "attention.compress_ratios", p + "attention.kv_source_layers",
        p + "attention.indexer.source_layers", p + "ple.layers"}))
    ratios = meta.get(p + "attention.compress_ratios")
    if (meta.get("general.architecture") != DEEPSEEK41_ARCH or meta.get(p + "block_count") != 40
            or not isinstance(ratios, list) or len(ratios) < 40 or any(r not in (0, 1, 2) for r in ratios[:40])
            or meta.get(p + "attention.kv_source_layers") != list(_DSV41_KV_SOURCES)
            or meta.get(p + "attention.indexer.source_layers") != list(_DSV41_INDEXER_SOURCES)
            or meta.get(p + "ple.layers") != list(_DSV41_ENGRAM_BLOCKS)):
        raise ValueError("the metadata is not the validated six-card DeepSeek-V4.1 layout")

    def tensor(name: str, shape: tuple[int, ...], types: frozenset[int] | tuple[int, ...]) -> int:
        got, kind, nbytes = _mapped_tensor(tensors, name)
        if got != shape or kind not in types:
            raise ValueError(f"unexpected type {kind} or shape {list(got)} for {name}")
        return nbytes

    def f32(name: str, *shape: int, types: tuple[int, ...] = (_GGML_F32, _GGML_BF16)) -> int:
        tensor(name, shape, types)
        return 4 * math.prod(shape)  # Loader::f32 widens BF16 / Q8_0 to F32

    def dense(name: str, *shape: int, types: frozenset[int] | tuple[int, ...] = _DSV41_DENSE_TYPES) -> int:
        return tensor(name, shape, types)

    E, FF, V, X = 5120, 2304, 129280, 384
    ranks = [0] * DEEPSEEK41_EP_CARDS
    ranks[_DSV41_EMBD_RANK] += dense("token_embd.weight", E, V, types=_DSV41_EMBED_TYPES)
    ranks[_DSV41_HEAD_RANK] += f32("output_norm.weight", E) + dense("output.weight", E, V)
    for il, owner in enumerate(_DSV41_BLOCK_OWNER):
        b = f"blk.{il}."
        for bank, shape in (("ffn_gate_exps", (E, FF, X)), ("ffn_up_exps", (E, FF, X)), ("ffn_down_exps", (FF, E, X))):
            each = tensor(f"{b}{bank}.weight", shape, _DSV41_EXPERT_TYPES) // X
            if each % 4:
                raise ValueError(f"misaligned routed bank {b}{bank}.weight")
            ranks = [r + 64 * each for r in ranks]  # Loader::expert_slice: kLocalExperts on every rank
        q8_f32 = (_GGML_F32, _GGML_BF16, _GGML_Q8_0)
        own = (f32(b + "attn_norm.weight", E) + f32(b + "attn_sinks.weight", 64)
               + dense(b + "attn_q_a.weight", E, 1280) + f32(b + "attn_q_a_norm.weight", 1280)
               + dense(b + "attn_q_b.weight", 1280, 32768) + dense(b + "attn_kv.weight", E, 512)
               + f32(b + "attn_kv_a_norm.weight", 512) + dense(b + "attn_output_a.weight", 4096, 8192)
               + dense(b + "attn_output_b.weight", 8192, E)
               + f32(b + "hc_attn_fn.weight", 20480, 24, types=q8_f32) + f32(b + "hc_attn_base.weight", 24)
               + f32(b + "hc_attn_scale.weight", 3)
               + f32(b + "hc_ffn_fn.weight", 20480, 24, types=q8_f32)
               + f32(b + "hc_ffn_base.weight", 24) + f32(b + "hc_ffn_scale.weight", 3) + f32(b + "ffn_norm.weight", E)
               + f32(b + "ffn_gate_inp.weight", E, X, types=(_GGML_F32,)) + f32(b + "exp_probs_b.bias", X)
               + dense(b + "ffn_gate_shexp.weight", E, FF) + dense(b + "ffn_up_shexp.weight", E, FF)
               + dense(b + "ffn_down_shexp.weight", FF, E))
        if il in _DSV41_KV_SOURCES:
            own += (f32(b + "attn_compressor_kv.weight", E, 512, types=q8_f32)
                    + f32(b + "attn_compressor_norm.weight", 512)
                    + (f32(b + "attn_compressor_gate.weight", E, 512, types=q8_f32) if ratios[il] > 1 else 0)
                    + f32(b + "indexer.attn_k.weight", 512, 128, types=q8_f32)
                    + f32(b + "indexer.k_norm.weight", 128))
        if il in _DSV41_INDEXER_SOURCES:
            own += (f32(b + "indexer.attn_q_b.weight", 1280, 4096, types=q8_f32)
                    + f32(b + "indexer.proj.weight", E, 32, types=q8_f32))
        if il in _DSV41_ENGRAM_BLOCKS:
            own += dense(b + "engram_kv.weight", 6144, 25600) + f32(b + "engram_gate.weight", E, 4, types=(_GGML_F32,))
        ranks[owner] += own
    return ranks


def _dspark_rank_bytes(path: Path) -> list[int]:
    """Device bytes on logical ranks 0..5 as DeepSeek41DsparkDrafter::estimate_vram_bytes counts them (the component
    the target preflight folds into each rank's runtime). Raises ValueError unless every one of the file's tensors is
    the validated three-stage layout's, as DeepSeek41DsparkDrafter::validate_file requires."""
    meta, tensors = _gguf_tables([path], frozenset({"general.architecture", "dflash.block_count",
                                                    "dflash.expert_count"}))
    if (meta.get("general.architecture"), meta.get("dflash.block_count"), meta.get("dflash.expert_count")) \
            != ("dflash", 3, 128):
        raise ValueError("not the validated three-stage, 128-expert DSpark layout")
    used: set[str] = set()

    def need(name: str, kind: int, *shape: int) -> int:  # type and shape padded to four dimensions
        got, got_kind, nbytes = _mapped_tensor(tensors, name)
        if got_kind != kind or got + (1,) * (4 - len(got)) != shape + (1,) * (4 - len(shape)):
            raise ValueError(f"unexpected type {got_kind} or shape {list(got)} for {name}")
        used.add(name)
        return nbytes

    def take(nbytes: int) -> int:  # Arena::take
        return -(-max(nbytes, 1) // 256) * 256

    def floats(*counts: int) -> int:
        return sum(take(4 * c) for c in counts)

    E, FF, V, X, B, N = 5120, 2304, 129280, 128, 5, 128  # B: block rows (kBlockMax), N: injected rows (kInjectMax)
    ranks = []
    for r, count in enumerate(_DSPARK_RANK_EXPERTS):
        a = 0
        for s in range(3):
            for bank, k, n in (("ffn_gate_exps", E, FF), ("ffn_up_exps", E, FF), ("ffn_down_exps", FF, E)):
                name = f"blk.{s}.{bank}.weight"
                nbytes = need(name, _GGML_MXFP4, k, n, X)
                if len(tensors[name][0]) != 3:  # DsparkWeights::expert_bytes
                    raise ValueError(f"{name} is not a three-dimensional expert bank")
                a += take(nbytes // X * count)
        a += floats(FF, FF, FF, B * 3 * FF)  # ex_g, ex_u, ex_a, ex_a_batch
        if r in (_DSV41_EMBD_RANK, _DSV41_HEAD_RANK):
            a += floats(B * E)  # block rows: embedded on rank 4, handed to rank 5
        if r == _DSV41_HEAD_RANK:
            def q8(name: str, k: int, n: int) -> int:
                return take(need(name, _GGML_Q8_0, k, n))

            def f(name: str, *shape: int) -> int:
                return take(need(name, _GGML_F32, *shape))

            a += (q8("fc.weight", 3 * E, E) + f("enc.output_norm.weight", E) + f("output_norm.weight", E)
                  + f("conf_proj.weight", E + 256, 1) + take(need("markov_w1.weight", _GGML_BF16, 256, V))
                  + take(need("markov_w2.weight", _GGML_BF16, 256, V)))
            for s in range(3):
                b = f"blk.{s}."
                a += (f(b + "attn_norm.weight", E) + f(b + "attn_sinks.weight", 64) + q8(b + "attn_q_a.weight", E, 1280)
                      + f(b + "attn_q_a_norm.weight", 1280) + q8(b + "attn_q_b.weight", 1280, 32768)
                      + q8(b + "attn_kv.weight", E, 512) + f(b + "attn_kv_a_norm.weight", 512)
                      + q8(b + "attn_output_a.weight", 4096, 8192) + q8(b + "attn_output_b.weight", 8192, E)
                      + f(b + "hc_attn_fn.weight", 20480, 24) + f(b + "hc_attn_base.weight", 24)
                      + f(b + "hc_attn_scale.weight", 3) + f(b + "hc_ffn_fn.weight", 20480, 24)
                      + f(b + "hc_ffn_base.weight", 24) + f(b + "hc_ffn_scale.weight", 3) + f(b + "ffn_norm.weight", E)
                      + f(b + "ffn_gate_inp.weight", E, X) + f(b + "exp_probs_b.bias", X)
                      + q8(b + "ffn_gate_shexp.weight", E, FF) + q8(b + "ffn_up_shexp.weight", E, FF)
                      + q8(b + "ffn_down_shexp.weight", FF, E) + take(2 * N * 512))  # + the FP16 ring
            chunks = -(-V // 1024)  # markov_argmax_chunks
            a += (floats(N * 3 * E, N * E, N * E, N * 512, N * 512,  # taps_cat, inp_g_raw, inp_g, inj_kv_raw, inj_kv
                         B * 20480, B * 4, B * 4, B * 4, B * 16, B * 4, B * 4, B * 16,  # streams, HC pre/post/comb
                         B * E, B * 1280, B * 1280, B * 32768, B * 512, B * 512)  # cur, qa, qr, q, kv_raw, kv
                  + take(2 * (N + B) * 512)  # win_scratch (FP16)
                  + floats(B * 32768, B * 4096, B * 1024, B * 8192, B * E, B * X)  # attn .. router_logits
                  + take(8 * B * 3)  # route_packet: int32 ids + float weights per slot
                  + floats(B * FF, B * FF, B * FF, B * E, B * E, B * E, B * E, B * V, B * V)  # shared .. col_logits
                  + take(4 * (B + 1) + 4 * B) + floats(chunks) + take(4 * chunks))  # tok_conf, part_val, part_idx
        ranks.append(a + (4 << 20))
    if set(tensors) - used:
        raise ValueError(f"unexpected tensor {min(set(tensors) - used)}")
    return ranks


def _muse_peak_weight_bytes(tp: int) -> int:
    """Rank zero owns the target head, the input table and the widest FF shard."""
    if tp not in (1, 2, 4):
        raise ValueError("Muse Glimmer needs 1, 2 or 4 cards")

    def q4(k: int, n: int) -> int:
        return k // 256 * 144 * n

    embd, ff, vocab = 6656, 19968, 202048
    kv_dim = 128 * max(1, 2 // tp)
    local_ff = 256 * ((ff // 256 + tp - 1) // tp)
    tables = 2 * q4(embd, vocab) + embd * 4
    block = (4 * embd + 2 * 128) * 4 + 2 * q4(embd, 4096 // tp) + 2 * q4(embd, kv_dim)
    block += q4(4096, embd // tp) + 2 * q4(embd, local_ff) + q4(ff, embd // tp)
    return tables + 52 * block


def _kv_rank_bytes(dims: dict[str, Any], ctx: int, ranks: int, dtype: str) -> int | None:
    """Full-context KV payload on the busiest rank. Q8_0/Q4_0 include the half scale per block."""
    def layer(key: str, index: int, default: Any = None) -> Any:
        value = dims.get(key, default)
        if isinstance(value, list):
            if index >= len(value):
                raise ValueError(f"Incomplete layer metadata for {key} at layer {index}")
            return value[index]
        return value

    def row(width: int) -> int:
        if dtype == "FP16":
            return 2 * width
        return ((width + 31) // 32) * (34 if dtype == "Q8_0" else 18)

    layers = dims.get("num_hidden_layers")
    if type(layers) is not int or not 0 < layers <= 1024:
        return None
    if dims.get("kv_lora_rank") and dims.get("rope_dim"):
        # Absorbed MLA stores one latent vector and the RoPE key per layer.
        return layers * ctx * row(dims["kv_lora_rank"] + dims["rope_dim"])
    # A GGUF block_count includes nextn blocks. HF numbers them separately.
    trunk = layers - (dims.get("nextn") or 0)
    layers += dims.get("mtp_num_hidden_layers") or 0
    if not 0 < trunk <= layers <= 1024:
        return None
    interval = dims.get("full_attention_interval") or 1
    total = 0
    for i in range(layers):
        if i < trunk:
            if i >= trunk - (dims.get("shared_kv") or 0):
                continue
            if "layer_types" in dims:
                if layer("layer_types", i) in ("linear_attention", "conv"):
                    continue
            elif layer("recurrent", i, (i + 1) % interval != 0):
                continue
        heads = layer("num_attention_heads", i)
        kv_heads = layer("num_key_value_heads", i, heads)
        if kv_heads == 0:  # e.g. LFM convolution blocks
            continue
        key = layer("head_dim", i)
        if not key and heads and dims.get("hidden_size"):
            key = dims["hidden_size"] // heads
        value = layer("value_dim", i, key)
        tokens = ctx
        if layer("sliding_pattern", i) or (i < trunk and layer("layer_types", i) == "sliding_attention"):
            tokens = dims.get("swa_cache_rows") or min(ctx, dims.get("sliding_window") or ctx)
            key = dims.get("key_swa") or key
            value = dims.get("value_swa") or dims.get("key_swa") or value
        if not all(type(v) is int and v > 0 for v in (kv_heads, key, value)):
            return None
        # With fewer KV heads than ranks each rank still needs a whole head.
        local_heads = (kv_heads + ranks - 1) // ranks if i < trunk else kv_heads
        total += tokens * local_heads * (row(key) + row(value))
    return total or None


def _info_drafter(entry: ModelEntry, backend: str, dims: dict[str, Any]) -> dict[str, Any]:
    """Report model compatibility separately from the presence of a local drafter."""
    arch = entry.architecture.lower()
    kind = source = path = None
    if backend == "inkling2":
        kind, source = "DFlash-2", "external"
        if entry.drafter_path and Path(entry.drafter_path).is_file():
            path = entry.drafter_path
    elif backend == "b70-universal":
        if arch == DEEPSEEK41_ARCH:
            kind, source = "DSpark", "external"
            if entry.drafter_path and "dspark" in Path(entry.drafter_path).name.lower() \
                    and Path(entry.drafter_path).is_file():
                path = entry.drafter_path
            else:
                path = find_dspark_drafter(entry.local_path)
        elif arch in LFM_DSPARK_ARCHS:
            kind, source = "DSpark", "external"
            if entry.drafter_path and Path(entry.drafter_path).is_file():
                path = entry.drafter_path
        elif arch == "qwen4exp":
            if _auto_qwen4_dflash(entry.drafter_path):
                kind, source, path = "DFlash-2", "external", entry.drafter_path
            else:
                kind, source = "MTP", "automatic"
        elif arch in PROMPT_LOOKUP_ARCHS:
            kind, source = "PromptLookup", "built-in"
        elif arch in DRAFT_UNIVERSAL_ARCHS:
            kind, source = "MTP", "external"
            if arch in QWEN35_EMBEDDED_MTP_ARCHS and (dims.get("nextn") or embedded_mtp_layers(entry)):
                source = "embedded"
            elif entry.local_path:
                # Catalog sidecar detection handles DFlash, but MTP files require
                # --draft. Match the model and size, never a neighboring model.
                model = Path(entry.local_path)
                target = _model_tokens(model) - {"it"}
                for candidate in sorted(model.parent.glob("*.gguf")):
                    tokens = _model_tokens(candidate)
                    if ("mtp" in tokens and tokens - {"mtp", "it"} == target
                            and candidate != model and candidate.is_file()):
                        path = str(candidate)
                        break
    return {"kind": kind, "source": source, "path": path}


def _auto_group(gpus: list[GpuInfo]) -> list[GpuInfo]:
    """Keep PCI indices stable. Prefer the release GPU, then one supported SKU at a time."""
    if not gpus:
        return []
    best = max(gpus, key=lambda g: (g.is_b70, _gpu_is_supported_arc(g), bool(g.profile.dpas), g.vram_gib))
    return [g for g in gpus if g.profile == best.profile]


def estimate_model_info(entry: ModelEntry, opts: LaunchOptions) -> dict[str, Any]:
    """Estimate a single sequence without starting, downloading or probing the engine."""
    backend = _select_adapter(entry).name
    arch = entry.architecture.lower()
    ink = backend == "inkling2"
    dsv41 = backend == "b70-universal" and arch == DEEPSEEK41_ARCH
    notes = []
    default_ctx = Inkling2Adapter._inkling_tp([0])[1][0] if ink else 8192
    ctx = opts.ctx if opts.ctx is not None else default_ctx
    if ctx <= 0:
        raise ValueError("--ctx must be a positive token count")
    if dsv41 and (opts.cards is not None or opts.gpus is not None):
        # Offline sizing accepts an explicit topology even on hosts without those devices.
        B70UniversalAdapter._validate_deepseek41_selection(opts)
    elif opts.cards is not None and (not opts.cards or min(opts.cards) < 0 or len(set(opts.cards)) != len(opts.cards)):
        raise ValueError("--cards must contain distinct non-negative card indices")

    model = Path(entry.local_path) if entry.local_path else None
    dims = _info_metadata(model) if model else _catalog_dimensions(entry.id)
    if backend == "b70-universal" and arch == "muse-glimmer":
        requested = len(opts.cards) if opts.cards else opts.gpus
        B70UniversalAdapter._validate_muse_gpus(opts.gpus)
        B70UniversalAdapter._validate_muse_gpus(requested)
        if opts.gpus is not None and requested != opts.gpus:
            raise ValueError("Muse Glimmer --gpus must match the number of --cards")
        if opts.cards and any(type(c) is not int for c in opts.cards):
            raise ValueError("Muse Glimmer --cards must be integer card indices")
        # Muse's mirrored SWA ring always stores two copies of next_pow2(2048 + 256).
        dims["swa_cache_rows"] = 8192
    eff_ple = (
        validate_ple(entry, opts.ple, backend=backend)
        if opts.ple is not None
        else (entry.ple_path or (find_dsv41_engram_ple(entry.local_path) if dsv41 and entry.local_path else None))
    )
    weight_shards: list[Path] = []
    weights = _weight_bytes(entry, notes, shards_out=weight_shards if dsv41 else None, ple_path=eff_ple)
    target_ranks: list[int] | None = None
    if dsv41:
        if weight_shards:
            try:
                target_ranks = _dsv41_target_rank_bytes(weight_shards)
            except (OSError, ValueError, KeyError, struct.error):
                notes.append("Per-rank target weight layout is unvalidated; "
                             "weights_per_rank_gib is a per-card disk-size average.")
        elif not model:
            notes.append("Offline catalog estimate has no per-rank header table; "
                         "weights_per_rank_gib is a per-card file-size average.")
        else:
            notes.append("Per-rank target weight layout is unvalidated; "
                         "weights_per_rank_gib is a per-card disk-size average.")
    if not model:
        notes.append("Catalog estimate only. Run info again after downloading the checkpoint.")
    limit = dims.get("max_position_embeddings")
    if limit and ctx > limit:
        notes.append(f"Requested context exceeds the checkpoint's stated {limit} tokens.")
    dtype = "FP16"
    if opts.quality != "lossless":
        notes.append("This opt-in quality mode can change output tokens.")
        if not ink and not dsv41 and arch != "muse-glimmer":
            dtype = "Q4_0" if backend == "llama-server" and opts.quality == "speed" else "Q8_0"
        if backend == "b70-universal" and opts.quality == "speed" and arch not in ("qwen4exp", "muse-glimmer") and not dsv41:
            notes.append(f"The planner falls back to balanced for {arch}.")
    if dsv41:
        notes.append("DeepSeek-V4.1-Flash supports EP=1..8. Its sparse-attention FP16 KV cache is not modeled here.")
    if backend == "llama-server":
        notes.append("Single-card equivalent only. The llama-server fallback may run on CPU.")

    draft = _info_drafter(entry, backend, dims)
    if backend == "b70-universal" and arch == "muse-glimmer":
        if (muse_path := _checked_draft(opts)):
            draft = {"kind": "DFlash-2", "source": "external", "path": muse_path}
        else:
            notes.append("Muse DFlash-2 is optional. Pass --draft <GGUF> to include it in the estimate.")
    vision = _vision_projector(entry, opts, eligible=ink or (
        backend == "b70-universal" and arch in NATIVE_VISION_UNIVERSAL_ARCHS))
    if not vision and model and model.is_dir():
        # The catalog currently discovers mmproj automatically only for GGUFs.
        _, companion = _find_sidecars(model / f"{model.name}.gguf")
        if companion:
            vision = Path(companion)
            notes.append("Found a projector in the checkpoint directory. This launcher only auto-attaches it for GGUF.")
    extras = Path(entry.vision_path).stat().st_size if vision and entry.vision_path else 0
    if draft["path"] and not dsv41:
        drafter = Path(draft["path"])
        if drafter.is_dir():
            extras += sum(p.stat().st_size for p in drafter.iterdir()
                          if p.suffix.lower() == ".safetensors" and p.is_file())
        else:
            extras += drafter.stat().st_size
            if arch == "muse-glimmer":
                # Five layers of FP16 K/V, five FP32 target taps and 8 MiB for attention and selection.
                extras += 5 * 2 * 4096 * 1024 * 2 + 5 * 256 * 6656 * 4 + (8 << 20)

    def selected(cards: list[int]) -> list[int]:
        if ink:
            return Inkling2Adapter._inkling_tp(cards)[0]
        if dsv41:
            return cards[:DEEPSEEK41_MAX_CARDS]
        if backend == "b70-universal":
            return B70UniversalAdapter.single_cards(arch, cards)
        return cards[:1]

    def supports_ctx(n: int) -> bool:
        return not ink or ctx <= Inkling2Adapter._inkling_tp(list(range(n)))[2]

    devices = detect_intel_gpus()
    by_index = {g.index: g for g in devices}
    available = [g for g in devices if not g.busy]
    if opts.cards:
        chosen = selected(opts.cards)
        group = [by_index[i] for i in chosen if i in by_index]
    else:
        group = _auto_group(available or devices)
        if dsv41:
            group = group[:opts.gpus or DEEPSEEK41_EP_CARDS]
    # EP requires independent device memory on every selected rank.
    if dsv41 and any(g.profile.shared_memory for g in group):
        raise ValueError("DeepSeek-V4.1-Flash needs discrete GPU memory pools. A shared-memory GPU cannot supply them")
    # Strict native VRAM cap resolution: invalid syntax in any honored variable raises ValueError.
    if opts.cards:
        cap_ranks = max(1, len(chosen))
    elif opts.gpus:
        cap_ranks = opts.gpus
    elif dsv41:
        cap_ranks = min(len(group), DEEPSEEK41_EP_CARDS) or DEEPSEEK41_EP_CARDS
    else:
        cap_ranks = min(len(group), 4) or 1
    cap_info = _resolve_vram_caps_mib(cap_ranks, deepseek=dsv41)
    caps_mib: list[int] | None = cap_info["caps"]

    def cap_for_rank(r: int) -> int | None:
        return caps_mib[r] if caps_mib is not None and r < len(caps_mib) else None

    def capped_gpu_budgets(g: Any, avail_ram: float, m: int | None) -> tuple[float, float, float]:
        shared = bool(g.profile.shared_memory)
        phys_safe = float(g.safe_vram_gib(avail_ram))
        phys_hard = float(g.hard_vram_gib(avail_ram))
        phys_total = phys_safe if shared else float(g.vram_gib or 0.0)
        return _apply_vram_cap_budgets_gib(phys_total, phys_safe, phys_hard, m)

    ram = 0
    free = [g.index for g in group if not g.busy]
    hard_budget = 0.0
    selected_safe_budgets: list[float] = []
    selected_hard_budgets: list[float] = []
    if not devices:
        # Retain the offline G31 catalog estimate even on a host without sysfs.
        profile = GPU_PROFILES["b70"]
        capacity = profile.assumed_vram_gib
        budget = profile.safe_vram_gib()
        hard_budget = profile.hard_vram_gib()
        notes.append("No Intel GPUs detected. Assuming B70 capacity for offline sizing.")
    elif not group or (opts.cards and len(group) != len(chosen)):
        profile, capacity, budget, hard_budget = UNKNOWN, 0, 0, 0
    else:
        ram = read_mem_gib()[1] if any(g.profile.shared_memory for g in group) else 0
        limiting = min(group, key=lambda g: g.safe_vram_gib(ram))
        profile = limiting.profile
        budget = limiting.safe_vram_gib(ram)
        capacity = budget if profile.shared_memory else limiting.vram_gib
        selected_safe_budgets = [g.safe_vram_gib(ram) for g in group]
        selected_hard_budgets = [g.hard_vram_gib(ram) for g in group]
        hard_budget = min(selected_hard_budgets)
        if any(g.profile != profile for g in group):
            notes.append("Mixed GPUs. Using the smallest rank budget. Mixed-device TP is unverified.")
            cards_desc = ", ".join(
                f"card {g.index} ({g.profile.key}, {g.vram_gib:g} GiB: safe {g.safe_vram_gib(ram):.2f} GiB, "
                f"hard {g.hard_vram_gib(ram):.2f} GiB)" for g in group
            )
            notes.append(
                f"Asymmetric GPU budgets govern per rank from the smallest card: {cards_desc}. "
                "Per-card weights/KV placement must respect each card's own budget."
            )
        if profile.shared_memory:
            notes.append("Shared memory. Capacity is the conservative host RAM budget.")
        if profile.key == "a770":
            notes.append("A770 PCI ID covers 8 and 16 GiB. Assuming 8 GiB until capacity is known.")
    physical_capacity = capacity
    if caps_mib is not None:
        if group and selected_safe_budgets:
            n_active = max(1, min(cap_ranks, len(group)))
            eff = [capped_gpu_budgets(group[r], ram, cap_for_rank(r)) for r in range(n_active)]
            capacity = eff[0][0] if profile.shared_memory else min(t[0] for t in eff)
            selected_safe_budgets = [t[1] for t in eff]
            selected_hard_budgets = [t[2] for t in eff]
            budget = min(selected_safe_budgets)
            hard_budget = min(selected_hard_budgets)
        elif not group and profile.key == "b70":
            n_active = min(cap_ranks, len(caps_mib))
            eff = [
                _apply_vram_cap_budgets_gib(
                    float(profile.assumed_vram_gib), profile.safe_vram_gib(), profile.hard_vram_gib(), m)
                for m in caps_mib[:n_active]
            ]
            capacity = min(t[0] for t in eff)
            budget = min(t[1] for t in eff)
            hard_budget = min(t[2] for t in eff)
            physical_capacity = float(profile.assumed_vram_gib)
            selected_safe_budgets = [t[1] for t in eff]
            selected_hard_budgets = [t[2] for t in eff]
        notes.append(
            f"VRAM cap active from {cap_info['env_var']} in rank order ({len(caps_mib)} rank(s)): "
            f"{', '.join(str(m) + ' MiB' for m in caps_mib)}. "
            f"Using effective capacity {capacity:.2f} GiB, safe {budget:.2f} GiB, hard {hard_budget:.2f} GiB "
            f"(512 MiB hard reserve); hardware labels ({profile.key}, {profile.name}) and physical capacity "
            "are unchanged."
        )
        if cap_info["overrides"]:
            notes.append("B70_DSV41_VRAM_CAP_MIB overrides B70_VRAM_CAP_MIB (both validated).")
        over_phys = []
        if group and selected_safe_budgets:
            for r in range(min(cap_ranks, len(group))):
                m = cap_for_rank(r)
                phys_t = (float(group[r].safe_vram_gib(ram)) if group[r].profile.shared_memory
                          else float(group[r].vram_gib or group[r].profile.assumed_vram_gib))
                if m is not None and m / 1024.0 > phys_t:
                    card_label = (chosen[r] if opts.cards and r < len(chosen) else group[r].index)
                    over_phys.append(f"rank {r} (card {card_label}: cap {m} MiB > physical {phys_t:g} GiB)")
        elif physical_capacity > 0:
            for r, m in enumerate(caps_mib[:cap_ranks]):
                if m / 1024.0 > float(profile.assumed_vram_gib or physical_capacity or 0):
                    over_phys.append(f"rank {r} (cap {m} MiB > physical {physical_capacity:g} GiB)")
        if over_phys:
            notes.append("VRAM cap exceeds physical VRAM (clamped to physical): " + "; ".join(over_phys) + ".")
    if profile.key != "b70" and profile.key != UNKNOWN.key:
        skus = sorted({g.profile.name for g in group}) or [profile.name]
        notes.append(
            f"Planning for {' + '.join(skus)} (build target {profile.build_target}). "
            "The G31 release and B70 launch defaults are unverified here."
        )
    if not budget:
        notes.append("No usable GPU memory budget is known.")

    dspark_ranks: list[int] | None = None
    if dsv41:
        # Match automatic launch selection when hardware is known. Offline, keep the EP6 reference layout.
        ep = len(chosen) if opts.cards else (opts.gpus or (len(free) if budget and free else DEEPSEEK41_EP_CARDS))
        # info turns a discovered path into an explicit --draft in its suggested command.
        if opts.quality == "lossless" and _dsv41_may_stream_1214(
            entry, opts, ep, weights, cards=(chosen if opts.cards else free[:ep])
        ):
            draft["path"] = None
            draft["disabled_reason"] = "off by default for streamed experts"
            notes.append(_DSPARK_STREAM_DEFAULT)
        if draft["path"]:
            drafter = Path(draft["path"])
            try:
                dspark_ranks = _dspark_rank_bytes(drafter)
            except (OSError, ValueError, KeyError, struct.error):
                notes.append("DSpark companion layout is unvalidated. Owner overhead above the average is unknown.")
                dspark_total = drafter.stat().st_size
            else:
                dspark_total = sum(dspark_ranks)
            extras += (dspark_total + ep - 1) // ep
        else:
            dspark_ranks = [0] * DEEPSEEK41_EP_CARDS
        if ep != DEEPSEEK41_EP_CARDS:
            # The native byte models above describe only the six-rank placement. Reuse totals, never its owners.
            if target_ranks is not None:
                weights = sum(target_ranks)
            target_ranks = dspark_ranks = None
            notes.append(f"EP={ep} uses full-residency averages. Actual VRAM depends on expert placement "
                         "across VRAM, host RAM and NVMe (--moe-host-gb).")

    # Work in bytes until presentation. Count unsharded companions on the
    # busiest rank and keep a deficit visible instead of rounding it up to zero.
    per_rank_used = ([t + d for t, d in zip(target_ranks, dspark_ranks)]
                     if dsv41 and target_ranks is not None and dspark_ranks is not None else None)
    estimates = {}
    for n in ((ep,) if dsv41 else (1, 2, 4)):
        if len(selected(list(range(n)))) != n:
            continue
        if profile.shared_memory and n > 1:
            continue  # one host pool, never count it once per rank
        if dsv41:
            weight = ((sum(target_ranks) + n - 1) // n if target_ranks is not None
                      else ((weights + n - 1) // n if weights else None))
            kv = None
            peak_target = max(target_ranks) if target_ranks is not None else (weight or 0)
            peak_dspark = max(dspark_ranks) if dspark_ranks is not None else extras
            used = max(per_rank_used) if per_rank_used is not None else peak_target + peak_dspark
        else:
            weight = (weights + n - 1) // n if weights else None
            rank_extras = extras
            if backend == "b70-universal" and arch == "muse-glimmer":
                weight = _muse_peak_weight_bytes(n)
                if n > 1 and draft["path"] and not (os.environ.get("B70_MUSE_DRAFT_SPLIT") == "0"):
                    # Split DFlash-2 only shards Q/O/FFN weights across TP ranks. K/V, FC, conv and
                    # norms (~386 MB) are replicated per card, selector tensors (~210 MB) stay on
                    # rank 0, and KV ring/taps/scratch are replicated per card.
                    d_bytes = Path(draft["path"]).stat().st_size
                    d_kv_taps = 5 * 2 * 4096 * 1024 * 2 + 5 * 256 * 6656 * 4 + (8 << 20)
                    d_repl = min(d_bytes, 386_000_000)
                    d_rank0 = min(max(0, d_bytes - d_repl), 211_000_000)
                    d_sharded = max(0, d_bytes - d_repl - d_rank0)
                    rank_extras = (extras - d_bytes - d_kv_taps) + d_repl + d_rank0 + (d_sharded + n - 1) // n + d_kv_taps
            kv = _kv_rank_bytes(dims, ctx, n, dtype)
            used = (weight or 0) + (kv or 0) + rank_extras
        estimates[n] = (weight, kv, used)
    if dsv41 and per_rank_used is not None and opts.cards and len(group) == DEEPSEEK41_EP_CARDS:
        rank_safe = (selected_safe_budgets if len(selected_safe_budgets) == DEEPSEEK41_EP_CARDS
                     else [g.safe_vram_gib(ram) for g in group])
        fits_ep6 = all(per_rank_used[r] <= int(rank_safe[r] * _GIB)
                       for r in range(DEEPSEEK41_EP_CARDS))
        recommended = DEEPSEEK41_EP_CARDS if fits_ep6 and supports_ctx(DEEPSEEK41_EP_CARDS) else None
    else:
        recommended = next((n for n, (_, _, used) in estimates.items()
                            if budget and n >= entry.min_b70_cards and supports_ctx(n)
                            and used <= int(budget * _GIB)), None)
    if recommended is None and (budget or not dsv41):
        notes.append("The selected GPU count does not cover the full-residency estimate." if dsv41
                     else "No supported card count covers this estimate. Try a shorter context.")
    if opts.cards:
        cards = chosen
        if len(cards) not in estimates:
            raise ValueError("A shared-memory GPU cannot supply multiple independent VRAM ranks")
        ranks = len(cards)
        if cards != opts.cards:
            notes.append(f"The single-sequence planner uses only cards {cards} for {arch}.")
        if set(cards) - set(free):
            notes.append("Some selected cards are busy or were not detected.")
    else:
        ranks = recommended or (max(estimates) if budget or dsv41 else 1)
        if backend == "b70-universal" and arch == "muse-glimmer":
            ranks = opts.gpus or recommended or 1
            if ranks not in estimates:
                raise ValueError("A shared-memory GPU cannot supply multiple independent VRAM ranks")
        cards = free[:ranks] if budget and len(free) >= ranks else []
        if not cards:
            inv_cards = [
                g for g in group
                if WINDOWS and not g.pci_slot.startswith("level_zero:") and g.owner.startswith("inventory only")
            ]
            if inv_cards and shutil.which("sycl-ls") is None:
                sku_label = profile.key if len({g.profile for g in inv_cards}) <= 1 else "Arc B-series"
                notes.append(
                    f"Detected {len(inv_cards)} {sku_label} card(s) via Windows PCI/WMI inventory "
                    f"(sycl-ls not on PATH; Level Zero ordinal unverified). The estimate assumes {ranks}."
                )
            else:
                sku_label = profile.key if len({g.profile for g in group}) <= 1 else "Arc B-series"
                notes.append(f"Detected {len(free)} free {sku_label} cards. The estimate assumes {ranks}.")
    weight, kv, used = estimates[ranks]
    selected_gpus = ([by_index[i] for i in cards if i in by_index]
                     if dsv41 and len(cards) == DEEPSEEK41_EP_CARDS else [])
    if len(selected_gpus) == DEEPSEEK41_EP_CARDS:
        if caps_mib is not None:
            eff_g = [capped_gpu_budgets(selected_gpus[r], ram, cap_for_rank(r)) for r in range(DEEPSEEK41_EP_CARDS)]
            cap_r = [t[0] for t in eff_g]
            bud_r = [t[1] for t in eff_g]
        else:
            cap_r = [g.safe_vram_gib(ram) if g.profile.shared_memory else g.vram_gib for g in selected_gpus]
            bud_r = [g.safe_vram_gib(ram) for g in selected_gpus]
    else:
        cap_r = [capacity] * DEEPSEEK41_EP_CARDS
        bud_r = [budget] * DEEPSEEK41_EP_CARDS
    busiest_rank = busiest_card = None
    if dsv41 and per_rank_used is not None:
        busiest_rank = max(
            range(DEEPSEEK41_EP_CARDS),
            key=lambda r: (per_rank_used[r] - int(bud_r[r] * _GIB), per_rank_used[r], r),
        )
        if len(cards) == DEEPSEEK41_EP_CARDS:
            busiest_card = cards[busiest_rank]
        used = per_rank_used[busiest_rank]
        busiest_cap = cap_r[busiest_rank]
        remaining = int(busiest_cap * _GIB) - used
        safe_remaining = int(bud_r[busiest_rank] * _GIB) - used
    else:
        busiest_cap = capacity
        remaining = int(capacity * _GIB) - used
        safe_remaining = int(budget * _GIB) - used
    if not supports_ctx(ranks):
        notes.append(f"Requested context exceeds the Inkling limit for {ranks} card(s).")
    if busiest_cap and remaining < 0:
        notes.append("Estimated VRAM exceeds card capacity.")
    elif budget and safe_remaining < 0:
        notes.append("Estimated VRAM would consume the workspace reserve.")
    complete = weight is not None and kv is not None
    if not complete:
        notes.append("Missing size or attention dimensions. Card count is a lower bound and headroom is unknown.")
    fits_vram_val = safe_remaining >= 0 if budget and (complete or safe_remaining < 0) else None
    if dsv41 and per_rank_used is not None and len(selected_gpus) == DEEPSEEK41_EP_CARDS:
        hard_bud_r = ([t[2] for t in eff_g] if caps_mib is not None
                      else [g.hard_vram_gib(ram) for g in selected_gpus])
        hard_remaining_bytes = min(int(hard_bud_r[r] * _GIB) - per_rank_used[r] for r in range(DEEPSEEK41_EP_CARDS))
        hard_remaining_gib = hard_remaining_bytes / _GIB if fits_vram_val is not None else None
    else:
        hard_remaining_gib = (
            (hard_budget * _GIB - used) / _GIB if hard_budget and fits_vram_val is not None else None
        )
    if fits_vram_val is None:
        fit_status = None
    elif fits_vram_val:
        fit_status = "fits"
    elif hard_remaining_gib is not None and hard_remaining_gib >= 0:
        fit_status = "tight"
    else:
        fit_status = "exceeds"
    recommended_hard = next(
        (n for n, (_, _, n_used) in estimates.items()
         if hard_budget and n >= entry.min_b70_cards and supports_ctx(n) and n_used <= int(hard_budget * _GIB)),
        None,
    ) if not dsv41 else recommended
    # Report hard-reserve fit separately from the advisory workspace reserve: a 15 GiB model on a
    # 16 GiB card can be a tight fit at short context rather than impossible.
    notes[:] = [n for n in notes if not (fit_status == "tight" and n in (
        "No supported card count covers this estimate. Try a shorter context.",
        "The selected GPU count does not cover the full-residency estimate.",
    ))]
    if fit_status == "tight":
        notes.append(
            f"Tight fit: weights+KV+companions ({used / _GIB:.2f} GiB) fit within card capacity after only the "
            f"{HARD_VRAM_RESERVE_GIB} GiB (512 MiB) engine hard VRAM reserve (hard headroom {hard_remaining_gib:.2f} GiB), "
            f"but exceed the conservative {budget:.2f} GiB safe budget. Shorter --ctx increases headroom."
        )
    assumptions = ("Estimates assume evenly split weights and full context. Headroom excludes runtime workspace."
                   if busiest_rank is None else
                   "Weights and Companions show six-rank averages; busiest_rank_* tracks limiting logical rank "
                   "weights + DSpark arena (target sparse KV and runtime workspace excluded).")
    if backend == "b70-universal" and arch == "muse-glimmer":
        assumptions = ("Rank zero holds both embedding and output tables, the widest FF shard and any "
                       "vision projector. TP4 replicates each KV head twice. Excludes workspace.")
    if fit_status is not None and hard_budget:
        assumptions += (f" Fit={fit_status}: {used / _GIB:.2f} GiB model state vs {budget:.2f} GiB safe budget "
                       f"(advisory reserve) and {hard_budget:.2f} GiB budget before only the "
                       f"{HARD_VRAM_RESERVE_GIB} GiB engine hard reserve.")
    return {
        "backend": backend, "ctx": ctx, "context_length": limit, "mode": opts.quality,
        "cards": cards, "rank_count": ranks, "recommended_cards": recommended,
        "recommended_cards_hard": recommended_hard,
        "gpu_profile": profile.key, "build_target": profile.build_target,
        "capacity_per_rank_gib": capacity or None, "kv_dtype": dtype,
        "physical_capacity_per_rank_gib": (physical_capacity or None) if caps_mib is not None else (capacity or None),
        "vram_cap_mib_per_rank": list(caps_mib) if caps_mib is not None else None,
        "vram_cap_env": cap_info["env_var"],
        "safe_budget_per_rank_gib": budget,
        "hard_budget_per_rank_gib": hard_budget or None,
        "hard_vram_reserve_gib": HARD_VRAM_RESERVE_GIB,
        "hard_headroom_per_rank_gib": hard_remaining_gib if complete or fit_status is not None else None,
        "fit_status": fit_status,
        "fits_hard_vram": (hard_remaining_gib >= 0) if hard_remaining_gib is not None else None,
        "selected_gpu_safe_budgets_gib": selected_safe_budgets,
        "selected_gpu_hard_budgets_gib": selected_hard_budgets,
        "model_suggestions": [{"id": m.model_id, "quant": m.quant}
                              for m in recommend_models([budget] * ranks)],
        "weights_per_rank_gib": weight / _GIB if weight is not None else None,
        "kv_per_rank_gib": kv / _GIB if kv is not None else None,
        "companions_gib": extras / _GIB,
        "per_rank_weights_gib": [w / _GIB for w in target_ranks] if target_ranks is not None else None,
        "per_rank_companions_gib": [c / _GIB for c in dspark_ranks] if dspark_ranks is not None else None,
        "busiest_rank": busiest_rank,
        "busiest_card": busiest_card,
        "busiest_rank_weights_gib": target_ranks[busiest_rank] / _GIB if busiest_rank is not None else None,
        "busiest_rank_companions_gib": dspark_ranks[busiest_rank] / _GIB if busiest_rank is not None else None,
        "busiest_rank_used_gib": used / _GIB if busiest_rank is not None else None,
        "busiest_rank_weight_headroom_gib": (
            remaining / _GIB if busiest_rank is not None and busiest_cap else None
        ),
        "headroom_per_rank_gib": remaining / _GIB if complete and capacity else None,
        "fits_vram": fits_vram_val,
        "drafter": draft, "vision_path": str(vision) if vision else None,
        "assumptions": assumptions,
        "warnings": notes,
    }


def build_launch_plan(entry: ModelEntry, opts: LaunchOptions, free_cards: list[int] | None = None) -> LaunchPlan:
    """Route a model entry to the highest-priority compatible backend adapter."""
    if free_cards is None:
        gpus = detect_intel_gpus()
        free_cards = [g.index for g in gpus if _gpu_is_supported_arc(g) and not g.busy]
    flags = serving_flags(entry, opts)
    plan = _select_adapter(entry).plan(entry, opts, free_cards)
    try:
        helper = (opts.vision_helper or "").strip()
        if helper and "--vision" not in plan.command and urlsplit(helper).scheme not in ("http", "https"):
            helper_card = opts.vision_helper_card
            if helper_card is None:
                choices = set(free_cards) - set(plan.cards)
                if not choices:
                    raise ValueError(
                        "No free B70 card for the managed --vision-helper; "
                        "supply a helper URL or an explicit --vision-helper-card"
                    )
                helper_card = min(choices)
                flags.extend(["--vision-helper-card", str(helper_card)])
            plan.vision_helper_card = helper_card
        plan.command.extend(flags)
        return plan
    except BaseException:
        plan.cleanup_temp_files()
        raise


def start_worker(
    plan: LaunchPlan, wait_ready_s: float = 300.0, *, check_cancelled: Callable[[], None] = lambda: None,
) -> WorkerHandle:
    """Own both process groups and the plan's files until the caller gets a ready handle."""
    proc = handle = None
    try:
        log_dir = get_b70_home() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        log_path = log_dir / f"{plan.backend}-{plan.model_id}-{ts}.log"
        with log_path.open("wb") as log_fh:
            check_cancelled()
            proc = subprocess.Popen(
                plan.command, cwd=plan.cwd, env=plan.env, stdout=log_fh,
                stderr=subprocess.STDOUT, **process_group_options(),
            )
            handle = WorkerHandle(plan=plan, process=proc, log_path=log_path, started_at=time.time())

        _wait_for_worker(handle, wait_ready_s, check_cancelled)
        if plan.ctxkeeper_command and plan.ctxkeeper_port:
            ck_log = log_dir / f"ctxkeeper-{plan.model_id}-{ts}.log"
            handle.ctxkeeper_log_path = ck_log
            with ck_log.open("wb") as ck_fh:
                check_cancelled()
                handle.ctxkeeper_process = subprocess.Popen(
                    plan.ctxkeeper_command, stdout=ck_fh, stderr=subprocess.STDOUT, **process_group_options(),
                )
            for _ in range(20):
                check_cancelled()
                if handle.ctxkeeper_process.poll() is not None:
                    raise RuntimeError(f"ctxkeeper exited early. See {ck_log}")
                try:
                    with socket.create_connection(("127.0.0.1", plan.ctxkeeper_port), timeout=0.25):
                        break
                except OSError:
                    time.sleep(0.15)
            else:
                raise TimeoutError(f"Timed out waiting for ctxkeeper on port {plan.ctxkeeper_port}. See {ck_log}")
        check_cancelled()
        return handle
    except BaseException:
        if handle is not None:
            stop_worker(handle)
        else:
            try:
                if proc is not None:
                    _terminate_pg(proc, timeout_s=10.0)
            finally:
                plan.cleanup_temp_files()
        raise


def _confirm_worker_health(handle: WorkerHandle, data: dict[str, Any]) -> None:
    obs_kind = data.get("observed_spec_kind") if isinstance(data.get("observed_spec_kind"), str) else None
    obs_depth = data.get("observed_spec_depth") if type(data.get("observed_spec_depth")) is int else None
    handle.observed_spec_kind = obs_kind
    handle.observed_spec_depth = obs_depth
    handle.observed_vision = data.get("vision") if isinstance(data.get("vision"), str) and data.get("vision") else None
    audio_val = data.get("native_audio") if isinstance(data.get("native_audio"), str) else data.get("audio")
    handle.observed_audio = audio_val if isinstance(audio_val, str) and audio_val else None
    tts_val = data.get("native_tts") if isinstance(data.get("native_tts"), str) else None
    handle.observed_tts = tts_val if isinstance(tts_val, str) and tts_val else None
    t2w_val = data.get("native_token2wav") if isinstance(data.get("native_token2wav"), str) else data.get("token2wav")
    handle.observed_token2wav = t2w_val if isinstance(t2w_val, str) and t2w_val else None
    ms_default = data.get("vision_max_slice_nums_default")
    handle.observed_max_slice_nums = ms_default if type(ms_default) is int else None
    ovs = data.get("omni_video_streaming")
    handle.observed_omni_video_streaming = ovs if type(ovs) is bool else None
    nomni = data.get("native_omni")
    handle.observed_native_omni = nomni if type(nomni) is bool else None
    cmd = handle.plan.command
    req_lookup = None
    if "--lookup" in cmd:
        idx = cmd.index("--lookup")
        if idx + 1 < len(cmd):
            req_lookup = int(cmd[idx + 1])
            if req_lookup > 0 and not (obs_kind == "lookup" and obs_depth == req_lookup):
                raise RuntimeError(
                    f"Worker on {handle.base_url()} did not confirm --lookup {req_lookup} (/health reported "
                    f"observed_spec_kind={obs_kind!r}, observed_spec_depth={obs_depth!r}); use a matching "
                    "Wave-21X+ b70_engine and universal_server.py pair or omit --lookup."
                )
    elif handle.plan.env.get("B70_PROMPT_LOOKUP") == "0":
        # Legacy servers receive lookup-off only through the child environment.
        req_lookup = 0
    if req_lookup == 0 and obs_kind == "lookup":
        raise RuntimeError(
            f"Worker on {handle.base_url()} activated prompt lookup (depth={obs_depth!r}) "
            "despite explicit --lookup 0."
        )
    if "--slots" in cmd and "deepseek41" in handle.plan.topology_label.lower():
        idx = cmd.index("--slots")
        if idx + 1 < len(cmd):
            req_slots = int(cmd[idx + 1])
            obs_slots = data.get("slots") if type(data.get("slots")) is int else None
            if req_slots > 1 and obs_slots != req_slots:
                raise RuntimeError(
                    f"Worker on {handle.base_url()} did not confirm --slots {req_slots} (/health reported "
                    f"slots={obs_slots!r}); use a matching Wave-32+ b70_engine and universal_server.py pair "
                    "or run with --slots 1."
                )
    if obs_kind is not None:
        confirmed_lbl: str | None = None
        if obs_kind == "lookup" and obs_depth:
            confirmed_lbl = f"Lookup k={obs_depth}"
        elif obs_kind == "none":
            confirmed_lbl = "plain"
        elif obs_kind in ("dspark", "dflash2") and "deepseek41" in handle.plan.topology_label.lower() and obs_depth:
            confirmed_lbl = f"DSpark k={obs_depth}"
        if confirmed_lbl is not None:
            handle.confirmed_fidelity_badge = re.sub(
                r"\|\s*(?:Lookup k=\d+|DSpark k=\d+|plain)\s*\|",
                f"| {confirmed_lbl} |",
                handle.plan.fidelity_badge,
                count=1,
            )


def _wait_for_worker(handle: WorkerHandle, wait_ready_s: float, check_cancelled: Callable[[], None]) -> None:
    plan, proc, log_path = handle.plan, handle.process, handle.log_path
    deadline = time.monotonic() + wait_ready_s
    health_url = f"{handle.base_url()}/health"
    models_url = f"{handle.base_url()}/v1/models"
    while time.monotonic() < deadline:
        check_cancelled()
        if proc.poll() is not None:
            raise RuntimeError(
                f"Engine '{plan.backend}' exited early (rc={proc.returncode}). Log ({log_path}):\n{_tail_file(log_path)}"
            )
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    try:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        return  # Legacy plain-text health response
                    st = str(data.get("status", "")).lower()
                    if st == "fault":
                        detail = (data.get("cards") or [{}])[0].get("detail", "")
                        raise RuntimeError(
                            f"Engine '{plan.backend}' reported fault ({detail}). Log ({log_path}):\n{_tail_file(log_path)}"
                        )
                    if st in ("ready", "ok"):
                        _confirm_worker_health(handle, data)
                        return
        except urllib.error.HTTPError as exc:
            # Only older servers without /health may fall back to /v1/models.
            if exc.code == 404:
                try:
                    with urllib.request.urlopen(models_url, timeout=2.0) as resp:
                        if resp.status == 200:
                            return
                except (OSError, http.client.HTTPException):
                    pass
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.5)

    raise TimeoutError(
        f"Timed out after {wait_ready_s:.0f}s waiting for {plan.backend} on {handle.base_url()}.\n"
        f"Log ({log_path}):\n{_tail_file(log_path)}"
    )


def _read_proc_stat_identity(pid: int) -> tuple[int, int, str] | None:
    """Return (ppid, starttime_ticks, state) for a live Linux PID, or None if unavailable."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    rest = raw[rparen + 2 :].split()
    # Field 3 is state (rest[0]), field 4 is ppid (rest[1]), field 22 is starttime (rest[19]).
    if len(rest) <= 19:
        return None
    try:
        return int(rest[1]), int(rest[19]), rest[0]
    except ValueError:
        return None


def _collect_descendant_identities(root_pid: int) -> dict[int, int]:
    """Snapshot {pid: starttime_ticks} for all current Linux descendants of root_pid (excluding root_pid)."""
    if WINDOWS or isinstance(root_pid, bool) or not isinstance(root_pid, int) or root_pid <= 0 or not Path("/proc").is_dir():
        return {}
    children_by_ppid: dict[int, list[tuple[int, int]]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return {}
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        ident = _read_proc_stat_identity(pid)
        if ident is None:
            continue
        ppid, starttime, state = ident
        if state == "Z":
            continue
        children_by_ppid.setdefault(ppid, []).append((pid, starttime))
    descendants: dict[int, int] = {}
    stack = list(children_by_ppid.get(root_pid, ()))
    while stack:
        pid, starttime = stack.pop()
        if pid == root_pid or pid in descendants:
            continue
        descendants[pid] = starttime
        for child in children_by_ppid.get(pid, ()):
            if child[0] not in descendants:
                stack.append(child)
    return descendants


def _alive_owned_pids(owned: dict[int, int]) -> list[int]:
    """Return PIDs from `owned` still alive with the exact matching kernel starttime (PID-reuse safe)."""
    alive: list[int] = []
    for pid, expected_start in owned.items():
        ident = _read_proc_stat_identity(pid)
        if ident is None:
            continue
        _ppid, actual_start, state = ident
        if actual_start == expected_start and state != "Z":
            alive.append(pid)
    return alive


def _sweep_owned_descendants(owned: dict[int, int], *, grace_s: float = 1.0) -> None:
    """Terminate verified owned descendants (including detached start_new_session children, #807)."""
    alive = _alive_owned_pids(owned)
    if not alive:
        return
    for pid in alive:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + max(0.05, grace_s)
    while time.time() < deadline:
        alive = _alive_owned_pids(owned)
        if not alive:
            return
        time.sleep(0.05)
    still = _alive_owned_pids(owned)
    for pid in still:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    kill_deadline = time.time() + 0.5
    while time.time() < kill_deadline and _alive_owned_pids(owned):
        time.sleep(0.02)


def _terminate_pg(proc: subprocess.Popen | None, timeout_s: float = 8.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    if WINDOWS:
        # Workers own a console group. Prefer a break, then terminate only this child.
        try:
            if hasattr(signal, "CTRL_BREAK_EVENT"):
                try:
                    os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
                    proc.wait(timeout=timeout_s)
                    return
                except (OSError, subprocess.TimeoutExpired):
                    pass
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        except ProcessLookupError:
            pass
        return
    pgid: int | None = None
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pass
    owned_descendants = _collect_descendant_identities(proc.pid)
    try:
        proc.terminate()
    except OSError:
        pass
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            if pgid is not None:
                try:
                    os.killpg(pgid, 0)
                except OSError:
                    _sweep_owned_descendants(owned_descendants, grace_s=1.0)
                    return
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except OSError:
                    _sweep_owned_descendants(owned_descendants, grace_s=1.0)
                    return
                sweep_deadline = time.time() + 1.0
                while time.time() < sweep_deadline:
                    try:
                        os.killpg(pgid, 0)
                    except OSError:
                        _sweep_owned_descendants(owned_descendants, grace_s=1.0)
                        return
                    time.sleep(0.05)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
            _sweep_owned_descendants(owned_descendants, grace_s=1.0)
            return
        time.sleep(0.1)
    for pid, starttime in _collect_descendant_identities(proc.pid).items():
        owned_descendants.setdefault(pid, starttime)
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(0.5)
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        pass
    _sweep_owned_descendants(owned_descendants, grace_s=1.0)


def stop_worker(handle: WorkerHandle) -> None:
    """Cleanly stop ctxkeeper sidecar + engine process group and remove temp config files."""
    try:
        if handle.ctxkeeper_process is not None:
            _terminate_pg(handle.ctxkeeper_process, timeout_s=4.0)
    finally:
        try:
            _terminate_pg(handle.process, timeout_s=25.0)
        finally:
            handle.plan.cleanup_temp_files()


def _tail_file(path: Path, lines: int = 40) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(data[-lines:])
    except OSError:
        return ""
