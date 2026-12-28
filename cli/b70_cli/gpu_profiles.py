"""Offline Intel GPU identification and conservative Arcane sizing hints.

Keep this leaf module independent of hardware discovery and the model catalog.
PCI IDs and limits are sourced in docs/intel-gpu-support-matrix.md. A match
identifies a device family. Only the runtime can qualify a kernel or peer link.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

# Intel Arc B-series cards supported by the planner's Arc auto-selection.
SUPPORTED_ARC_SKUS = ("b70", "b60", "b50", "b580", "b570")
SUPPORTED_ARC_KEYS = frozenset(SUPPORTED_ARC_SKUS)
# Native engine hard VRAM reserve (512 MiB); distinct from advisory workspace/KV headroom.
HARD_VRAM_RESERVE_GIB = 0.5


@dataclass(frozen=True)
class GpuProfile:
    key: str
    name: str
    pci_ids: tuple[int, ...]
    name_pattern: str
    xe_arch: str
    chip: str
    xe_cores: int | None
    vram_gib: int | None  # nominal board capacity, absent on shared/unknown devices
    dpas: bool | None
    slm_bytes: int  # programmable limit per work-group
    subgroup_sizes: tuple[int, ...]
    p2p: str  # expectation only, never an instruction to enable direct copies
    build_target: str
    shared_memory: bool = False

    @property
    def assumed_vram_gib(self) -> int:
        """Dedicated capacity to assume from PCI alone, before a device query."""
        # Desktop A770 boards with the same ID ship with either 8 or 16 GiB.
        return 8 if self.key == "a770" else self.vram_gib or 0

    def safe_vram_gib(
        self, *, vram_gib: float | None = None, free_gib: float | None = None,
        available_ram_gib: float | None = None,
    ) -> float:
        """Estimate a single rank's budget for weights, full-width KV and companions.

        vram_gib is the device-visible capacity, free_gib the optional current
        free amount. An iGPU also needs host MemAvailable. Treat a reported zero
        as exhausted, never as a request to substitute the nominal capacity.
        """
        if self.shared_memory:
            ram = _positive(available_ram_gib)
            capacity = min(ram / 2, max(0.0, ram - 4))
        else:
            capacity = self.vram_gib if vram_gib is not None else self.assumed_vram_gib
        if not capacity:
            return 0.0
        if vram_gib is not None:
            capacity = min(capacity, _positive(vram_gib))
        free = capacity if free_gib is None else min(capacity, _positive(free_gib))
        return max(0.0, free - max(1.0, capacity / 8))

    def hard_vram_gib(
        self, *, vram_gib: float | None = None, free_gib: float | None = None,
        available_ram_gib: float | None = None,
    ) -> float:
        """Budget before only the engine's 512 MiB hard reserve (no advisory KV/workspace margin)."""
        if self.shared_memory:
            ram = _positive(available_ram_gib)
            capacity = min(ram / 2, max(0.0, ram - 4))
        else:
            capacity = self.vram_gib if vram_gib is not None else self.assumed_vram_gib
        if not capacity:
            return 0.0
        if vram_gib is not None:
            capacity = min(capacity, _positive(vram_gib))
        free = capacity if free_gib is None else min(capacity, _positive(free_gib))
        return max(0.0, free - HARD_VRAM_RESERVE_GIB)

    @property
    def is_supported_arc(self) -> bool:
        return self.key in SUPPORTED_ARC_KEYS

    @property
    def is_arc_b_series(self) -> bool:
        return self.is_supported_arc


def is_supported_arc(profile_or_key: GpuProfile | str | None) -> bool:
    """True for Arc B-series profiles/keys (b70, b60, b50, b580, b570)."""
    key = profile_or_key.key if isinstance(profile_or_key, GpuProfile) else profile_or_key
    return key in SUPPORTED_ARC_KEYS


is_arc_b_series = is_supported_arc


def _positive(value: float | None) -> float:
    return value if value is not None and math.isfinite(value) and value > 0 else 0.0


def _bmg(sku: str, ids: tuple[int, ...], cores: int, gib: int) -> GpuProfile:
    pro = sku in ("b70", "b60", "b50")
    chip = "G31" if sku == "b70" else "G21"
    return GpuProfile(
        sku, f"Intel Arc {'Pro ' if pro else ''}{sku.upper()}", ids, sku,
        "Xe2-HPG", f"BMG-{chip}", cores, gib, True, 128 * 1024, (16, 32),
        "probe" if pro else "host-staged", f"intel_gpu_bmg_{chip.lower()}",
    )


def _pvc(sku: str, ids: tuple[int, ...], cores: int, gib: int) -> GpuProfile:
    return GpuProfile(
        f"max{sku}", f"Intel Data Center GPU Max {sku}", ids, rf"(?:max|pvc) *{sku}",
        "Xe-HPC", "PVC", cores, gib, True, 128 * 1024, (16, 32), "xe-link-probe", "spir64",
    )


# Prefer specific SKU names over generic platform names. An unnamed G21,
# "Intel Arc Graphics" or "PVC" does not uniquely determine a memory tier.
GPU_PROFILES = {
    profile.key: profile for profile in (
        _bmg("b70", (0xE223,), 32, 32),
        _bmg("b60", (0xE211,), 20, 24),
        _bmg("b50", (0xE212,), 16, 16),
        _bmg("b580", (0xE209, 0xE20B), 20, 12),
        _bmg("b570", (0xE20C,), 18, 10),
        GpuProfile(
            "a770", "Intel Arc A770", (0x56A0,), "a770",
            "Xe-HPG", "ACM-G10", 32, 16, True, 64 * 1024, (8, 16, 32), "host-staged", "spir64",
        ),
        GpuProfile(
            "lnl", "Intel Core Ultra 200V (Lunar Lake)", (0x6420, 0x64A0, 0x64B0),
            r"lunar *lake|lnl(?: m)?|1[34]0v|core ultra (?:[579] )?2\d\dv",
            "Xe2-LPG", "LNL-M", None, None, True, 128 * 1024, (16, 32), "none",
            "intel_gpu_lnl_m", shared_memory=True,
        ),
        GpuProfile(
            "arl_h", "Intel Core Ultra 200H (Arrow Lake-H)", (0x7D51, 0x7DD1),
            r"arrow *lake h|arl h|1[34]0t|core ultra (?:[579] )?2\d\dh",
            "Xe-LPG+", "ARL-H", None, None, True, 64 * 1024, (8, 16, 32), "none",
            "spir64", shared_memory=True,
        ),
        # U/S and incomplete marketing names do not establish an XMX-capable H SKU.
        GpuProfile(
            "arl", "Intel Core Ultra (Arrow Lake)", (0x7D41, 0x7D67, 0xB640),
            r"arrow *lake|arl", "Xe-LPG", "ARL", None, None, None, 64 * 1024,
            (8, 16, 32), "none", "spir64", shared_memory=True,
        ),
        _pvc("1100", (0x0BD9, 0x0BDA, 0x0BDB), 56, 48),
        _pvc("1550", (0x0BD5, 0x0BD6), 128, 128),
    )
}
UNKNOWN = GpuProfile(
    "unknown", "Unknown Intel GPU", (), "", "unknown", "unknown", None, None,
    None, 0, (), "none", "spir64",
)
_BY_PCI = {device: p for p in GPU_PROFILES.values() for device in p.pci_ids}


def _pci_word(value: int | str) -> int | None:
    if isinstance(value, int):
        return value if 0 <= value <= 0xFFFF else None
    if isinstance(value, str) and re.fullmatch(r"(?:0x)?[0-9a-f]{1,4}", value.strip(), re.I):
        return int(value, 16)
    return None


def match_gpu(
    pci_id: int | str | None = None, name: str = "", *, vendor: int | str = 0x8086,
) -> GpuProfile:
    """Accept an integer, sysfs hex device, or vendor:device pair, then try the name."""
    if _pci_word(vendor) != 0x8086:
        return UNKNOWN
    if isinstance(pci_id, str) and ":" in pci_id:
        prefix, pci_id = pci_id.split(":", 1)
        if _pci_word(prefix) != 0x8086 or ":" in pci_id:
            return UNKNOWN
    if pci_id is not None:
        device = _pci_word(pci_id)
        if device in _BY_PCI:
            return _BY_PCI[device]
    # Token boundaries distinguish B70 from B700, A770 from A770M and 1550 from 1550VG.
    label = re.sub(r"\((?:r|tm)\)", " ", (name or "").casefold())
    label = re.sub(r"[^a-z0-9]+", " ", label)
    for profile in GPU_PROFILES.values():
        if re.search(rf"\b(?:{profile.name_pattern})\b", label):
            return profile
    return UNKNOWN


@dataclass(frozen=True)
class ModelProfile:
    """Catalog checkpoint and advisory per-rank GiB floors for a short text request."""

    model_id: str
    quant: str
    single_gib: float
    tp2_gib: float | None = None
    tp4_gib: float | None = None


# Larger candidates first. Include room for full 16-bit KV and replicated state
# on each rank. Keep these hints separate from the planner's byte-level estimate.
MODEL_PROFILES = (
    ModelProfile("qwen4-35b-a3b", "UD-Q4_K_XL", 36, 19, 11),
    ModelProfile("qwen3.8-27b-q8", "Q8_0", 30, 16, 9),
    ModelProfile("gemma-4-26b-a4b", "UD-Q8_K_XL", 28, 16, 9),
    ModelProfile("ornith-1.5-35b-a3b-q4-k-m", "Q4_K_M", 23, 12, 7),
    # XeBit4 is a directory checkpoint; its catalog "main" manifest file is config.json.
    ModelProfile("qwen4-35b-a3b-xebit4", "config.json", 22.5, 12.5, 7.5),
    ModelProfile("qwen3.8-27b-q4km", "Q4_K_M", 20, 11, 6),
    ModelProfile("glm-4.7-flash-ud-q4-k-xl", "UD-Q4_K_XL", 19, 11, 6),
    ModelProfile("inkling-2-mini", "UD-IQ4_XS", 18, 10, 6),
    ModelProfile("qwen4-35b-a3b-gsq-rco-iq3-s", "IQ3_S", 17.5, 10, 6),
    ModelProfile("muse-glimmer-1.5-30b", "INT4-Q4_K", 16.5, 10, 6.5),
    ModelProfile("gemma-4-12b", "Q8_0", 14, 8, 5),
    ModelProfile("qwen3.5-9b", "Q8_0", 10.5, 6, 4),
    ModelProfile("gemma-4-e4b", "UD-Q8_K_XL", 10),
    ModelProfile("qwen3.5-4b", "Q4_K_M", 5, 3, 2),
    ModelProfile("lfm3-1.7b", "NVFP4", 2.5),
    ModelProfile("lfm2-vl-1.6b", "Q8_0", 2),
)


def recommend_models(budgets_gib: Sequence[float]) -> tuple[ModelProfile, ...]:
    """Suggest checkpoints for one TP group using its smallest safe rank budget.

    Pass the result of safe_vram_gib for each card. Size replicas independently.
    This never changes the selected weights, quality mode or KV precision.
    """
    ranks = len(budgets_gib)
    if ranks not in (1, 2, 4):
        return ()
    budget = min(_positive(gib) for gib in budgets_gib)
    result = []
    for model in MODEL_PROFILES:
        floor = {1: model.single_gib, 2: model.tp2_gib, 4: model.tp4_gib}[ranks]
        if floor is not None and budget >= floor:
            result.append(model)
    return tuple(result)
