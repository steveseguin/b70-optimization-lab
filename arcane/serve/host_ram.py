"""Host-RAM integrity, swap and budget planning helpers (pure stdlib, CPU-only, no mmap).

RAM capacity decisions always use MemAvailable; low free RAM beside a large reclaimable page cache
is normal on model hosts. sysfs probes are read-only and fail safely on missing or corrupt state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import sys

_MIB = 1024 * 1024
_MEM_BLOCK_RE = re.compile(r"memory([0-9]+)\Z")
_EDAC_MC_RE = re.compile(r"mc([0-9]+)\Z")
_UINT_RE = re.compile(r"[0-9]+")
_BLOCK_SIZE_HEX_RE = re.compile(r"(?:0[xX])?[0-9a-fA-F]+")
_MEMMAP_PAIR = r"(?:0[xX][0-9a-fA-F]+|[0-9]+[KMGkmg]?)\\?\$(?:0[xX])?[0-9a-fA-F]+"
_MEMMAP_FENCE_RE = re.compile(rf"memmap={_MEMMAP_PAIR}(?:,{_MEMMAP_PAIR})*")
_BADRAM_PAIR = r"0[xX][0-9a-fA-F]+,0[xX][0-9a-fA-F]+"
_BADRAM_FENCE_RE = re.compile(rf"badram={_BADRAM_PAIR}(?:,{_BADRAM_PAIR})*")
_READ_TEXT_LIMIT = 65536


def _has_cmdline_persistence(tokens: list[str]) -> bool:
    """True only for paired badram=0xaddr,0xmask[,...] or memmap=<size>$<start> reserved-region tokens."""
    for tok in tokens:
        if _BADRAM_FENCE_RE.fullmatch(tok) or _MEMMAP_FENCE_RE.fullmatch(tok):
            return True
    return False


@dataclass(frozen=True)
class HostRamIntegrityReport:
    """Snapshot of Linux memory-block fencing, kernel cmdline persistence and EDAC presence."""

    available: bool = False
    block_size_bytes: int = 0
    online_blocks: int = 0
    offline_blocks: list[int] = field(default_factory=list)
    offline_mib: int = 0
    cmdline_has_badram_persistence: bool = False
    edac_mc_count: int = 0
    ecc_detected: bool = False
    warnings: tuple[str, ...] = ()
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "block_size_bytes": self.block_size_bytes,
            "online_blocks": self.online_blocks,
            "offline_blocks": list(self.offline_blocks),
            "offline_mib": self.offline_mib,
            "cmdline_has_badram_persistence": self.cmdline_has_badram_persistence,
            "edac_mc_count": self.edac_mc_count,
            "ecc_detected": self.ecc_detected,
            "warnings": list(self.warnings),
            "error": self.error,
        }


def _read_text(path: str) -> str:
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        return fh.read(_READ_TEXT_LIMIT)


def probe_host_ram_integrity(sysfs_mem_root: str = "/sys/devices/system/memory",
                             cmdline_path: str = "/proc/cmdline",
                             edac_root: str = "/sys/devices/system/edac/mc") -> HostRamIntegrityReport:
    """Inspect memory-block offlining, boot persistence and ECC/EDAC. Never raises on bad probes.

    Offline blocks without a `memmap=` or `badram=` boot token come back online after reboot;
    that and a host without EDAC (non-ECC RAM) are reported as non-fatal warnings.
    """
    if sys.platform != "linux":
        return HostRamIntegrityReport(error=f"unsupported platform {sys.platform!r}")

    # EDAC and kernel cmdline are independent probes: failure of either never throws.
    edac_mc_count = 0
    try:
        if os.path.isdir(edac_root):
            edac_mc_count = sum(
                1 for name in os.listdir(edac_root)
                if _EDAC_MC_RE.fullmatch(name) and os.path.isdir(os.path.join(edac_root, name))
            )
    except OSError:
        edac_mc_count = 0
    ecc_detected = edac_mc_count > 0

    cmdline_persistent = False
    try:
        cmdline_persistent = _has_cmdline_persistence(_read_text(cmdline_path).split())
    except OSError:
        cmdline_persistent = False

    warnings: list[str] = []
    if not ecc_detected:
        warnings.append(
            "No EDAC memory controller detected (edac_mc_count=0): host RAM is non-ECC or ECC is unreported"
        )

    try:
        if not os.path.isdir(sysfs_mem_root):
            return HostRamIntegrityReport(
                available=False, edac_mc_count=edac_mc_count, ecc_detected=ecc_detected,
                warnings=tuple(warnings), error=f"memory sysfs root not found: {sysfs_mem_root}",
            )
        raw_block = _read_text(os.path.join(sysfs_mem_root, "block_size_bytes")).strip()
        if _BLOCK_SIZE_HEX_RE.fullmatch(raw_block) is None:
            raise ValueError(f"invalid block_size_bytes {raw_block!r}")
        block_size_bytes = int(raw_block, 16)
        if block_size_bytes <= 0:
            raise ValueError(f"non-positive block_size_bytes {raw_block!r}")

        block_dirs: list[tuple[int, str]] = []
        for name in os.listdir(sysfs_mem_root):
            m = _MEM_BLOCK_RE.fullmatch(name)
            if m is not None and os.path.isdir(os.path.join(sysfs_mem_root, name)):
                block_dirs.append((int(m.group(1)), name))
        block_dirs.sort(key=lambda item: item[0])  # Numeric block index order, not lexicographic.

        online_count = 0
        offline: list[int] = []
        going_offline: list[int] = []
        for idx, dirname in block_dirs:
            state = _read_text(os.path.join(sysfs_mem_root, dirname, "state")).strip()
            if state == "online":
                online_count += 1
            elif state == "offline":
                offline.append(idx)
            elif state == "going-offline":
                going_offline.append(idx)
            else:
                raise ValueError(f"unexpected state {state!r} for {dirname}")
    except (OSError, ValueError) as exc:
        return HostRamIntegrityReport(
            available=False, edac_mc_count=edac_mc_count, ecc_detected=ecc_detected,
            warnings=tuple(warnings), error=str(exc),
        )

    if going_offline:
        warnings.append(
            f"{len(going_offline)} memory block(s) {going_offline} are in transitional going-offline state"
        )
    if offline and not cmdline_persistent:
        warnings.append(
            f"Offline memory blocks {offline} ({len(offline)} blocks) lack boot persistence "
            "(no memmap= or badram= token on kernel cmdline); they return online after reboot"
        )

    return HostRamIntegrityReport(
        available=True,
        block_size_bytes=block_size_bytes,
        online_blocks=online_count,
        offline_blocks=offline,
        offline_mib=((block_size_bytes * len(offline) + _MIB - 1) // _MIB
                     if offline and block_size_bytes > 0 else 0),
        cmdline_has_badram_persistence=cmdline_persistent,
        edac_mc_count=edac_mc_count,
        ecc_detected=ecc_detected,
        warnings=tuple(warnings),
    )


def read_swap_usage_mib(meminfo_path: str = "/proc/meminfo") -> int:
    """Used swap in MiB (ceiling of `(SwapTotal - SwapFree) / 1024`), or 0 when SwapTotal is absent or zero.

    Raises RuntimeError when swap lines lack a `kB` unit, are non-numeric (including underscores),
    negative, missing `SwapFree` while `SwapTotal` is present, or have `SwapFree > SwapTotal`.
    """
    swap_total_kib: int | None = None
    swap_free_kib: int | None = None
    try:
        with open(meminfo_path, "r", encoding="ascii", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if parts and parts[0] in ("SwapTotal:", "SwapFree:"):
                    if len(parts) != 3 or parts[2] != "kB" or _UINT_RE.fullmatch(parts[1]) is None:
                        raise RuntimeError(f"Corrupt {parts[0]} in {meminfo_path}: {line.strip()!r}")
                    val = int(parts[1])
                    if parts[0] == "SwapTotal:":
                        swap_total_kib = val
                    else:
                        swap_free_kib = val
    except OSError as exc:
        raise RuntimeError(f"Cannot read swap usage from {meminfo_path}: {exc}") from exc

    if swap_total_kib is None:
        return 0
    if swap_free_kib is None or swap_free_kib > swap_total_kib:
        raise RuntimeError(
            f"Invalid swap figures in {meminfo_path}: SwapTotal={swap_total_kib} SwapFree={swap_free_kib}"
        )
    if swap_total_kib == 0:
        return 0
    used_kib = swap_total_kib - swap_free_kib
    return (used_kib + 1023) // 1024


@dataclass(frozen=True)
class HostRamPlan:
    """Host-RAM admission decision and the resulting B70_HOST_CACHE_MB override.

    `existing_reserved_mib` means **uncommitted** reservations only (not already-faulted resident pages).
    `host_ram_est_mib`, when nonzero, is the model's full host-RAM estimate: demand is
    `max(host_ram_est_mib, prewarm_ram_mib + host_kv_cache_mib) + warm_ram_budget_mib`.
    All numeric inputs must be >= 0; negative values raise ValueError.
    When `swap_ok` is False, `recommended_host_cache_mib` is 0 so env overrides never enable full cache.
    """

    mem_available_mib: int
    floor_mib: int
    warm_ram_budget_mib: int
    prewarm_ram_mib: int
    host_kv_cache_mib: int
    swap_used_mib: int = 0
    baseline_swap_mib: int = 0
    max_swap_growth_mib: int = 0
    existing_reserved_mib: int = 0
    host_ram_est_mib: int = 0
    usable_mib: int = field(init=False)
    requested_mib: int = field(init=False)
    swap_growth_mib: int = field(init=False)
    swap_ok: bool = field(init=False)
    fits: bool = field(init=False)
    recommended_host_cache_mib: int = field(init=False)

    def __post_init__(self) -> None:
        for name in ("mem_available_mib", "floor_mib", "warm_ram_budget_mib", "prewarm_ram_mib",
                     "host_kv_cache_mib", "swap_used_mib", "baseline_swap_mib", "max_swap_growth_mib",
                     "existing_reserved_mib", "host_ram_est_mib"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        effective_req = max(self.host_ram_est_mib, self.prewarm_ram_mib + self.host_kv_cache_mib)
        usable = max(0, self.mem_available_mib - self.floor_mib)
        requested = effective_req + self.warm_ram_budget_mib
        swap_growth = max(0, self.swap_used_mib - self.baseline_swap_mib)
        swap_ok = swap_growth <= self.max_swap_growth_mib
        fits = (self.existing_reserved_mib + requested <= usable) and swap_ok
        room = max(0, usable - (requested - self.host_kv_cache_mib + self.existing_reserved_mib))
        if not swap_ok:
            recommended = 0
        else:
            recommended = self.host_kv_cache_mib if fits else min(self.host_kv_cache_mib, room)
        object.__setattr__(self, "usable_mib", usable)
        object.__setattr__(self, "requested_mib", requested)
        object.__setattr__(self, "swap_growth_mib", swap_growth)
        object.__setattr__(self, "swap_ok", swap_ok)
        object.__setattr__(self, "fits", fits)
        object.__setattr__(self, "recommended_host_cache_mib", max(0, recommended))

    def to_dict(self) -> dict:
        return {
            "mem_available_mib": self.mem_available_mib,
            "floor_mib": self.floor_mib,
            "warm_ram_budget_mib": self.warm_ram_budget_mib,
            "prewarm_ram_mib": self.prewarm_ram_mib,
            "host_kv_cache_mib": self.host_kv_cache_mib,
            "swap_used_mib": self.swap_used_mib,
            "baseline_swap_mib": self.baseline_swap_mib,
            "max_swap_growth_mib": self.max_swap_growth_mib,
            "existing_reserved_mib": self.existing_reserved_mib,
            "host_ram_est_mib": self.host_ram_est_mib,
            "usable_mib": self.usable_mib,
            "requested_mib": self.requested_mib,
            "swap_growth_mib": self.swap_growth_mib,
            "swap_ok": self.swap_ok,
            "fits": self.fits,
            "recommended_host_cache_mib": self.recommended_host_cache_mib,
        }

    def env_overrides(self) -> dict[str, str]:
        if self.host_kv_cache_mib > 0:
            return {"B70_HOST_CACHE_MB": str(self.recommended_host_cache_mib)}
        return {}


def compute_host_ram_plan(mem_available_mib: int, floor_mib: int, warm_ram_budget_mib: int,
                          prewarm_ram_mib: int, host_kv_cache_mib: int, swap_used_mib: int = 0,
                          baseline_swap_mib: int = 0, max_swap_growth_mib: int = 0,
                          existing_reserved_mib: int = 0, host_ram_est_mib: int = 0) -> HostRamPlan:
    """Fit model host demand + warm budget within `MemAvailable - floor_mib` and the swap cap.

    Demand is `max(host_ram_est_mib, prewarm_ram_mib + host_kv_cache_mib) + warm_ram_budget_mib`.
    `existing_reserved_mib` means **uncommitted** reservations only (not already-faulted resident pages).
    Raises ValueError on any negative parameter.
    """
    return HostRamPlan(
        mem_available_mib=mem_available_mib,
        floor_mib=floor_mib,
        warm_ram_budget_mib=warm_ram_budget_mib,
        prewarm_ram_mib=prewarm_ram_mib,
        host_kv_cache_mib=host_kv_cache_mib,
        swap_used_mib=swap_used_mib,
        baseline_swap_mib=baseline_swap_mib,
        max_swap_growth_mib=max_swap_growth_mib,
        existing_reserved_mib=existing_reserved_mib,
        host_ram_est_mib=host_ram_est_mib,
    )
