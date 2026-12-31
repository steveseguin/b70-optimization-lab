"""Host-RAM integrity, swap and budget planning helpers (pure stdlib, CPU-only, no mmap).

RAM capacity decisions always use MemAvailable; low free RAM beside a large reclaimable page cache
is normal on model hosts. sysfs probes are read-only and fail safely on missing or corrupt state.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
import re
import sys
import threading
from typing import Any

_MIB = 1024 * 1024
_MEM_BLOCK_RE = re.compile(r"memory([0-9]+)\Z")
_EDAC_MC_RE = re.compile(r"mc([0-9]+)\Z")
_UINT_RE = re.compile(r"[0-9]+")
_LLONG_MIN = -(1 << 63)
_LLONG_MAX = (1 << 63) - 1
_C_STRTOLL_BASE10_RE = re.compile(r"[ \t\n\x0b\x0c\r]*([+-]?)([0-9]+)")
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


DEFAULT_HOST_CACHE_MIB = 1024
DEFAULT_MULTI_REPLICA_FLOOR_MIB = 1024
DEEPSEEK41_1M_FP4_HOST_CACHE_MIB = 2048
_DSV41_FP4_ROW_BYTES = 356
_DSV41_F16_ROW_BYTES = 1280  # 640 halfs per compressed MLA row
# Match native arcane/include/runtime/xe2_host_cache.hpp:parse_host_cache_env() verbatim:
# exact lowercased "0" | "false" | "off" (no whitespace stripping and no "no" alias).
_DISABLE_HOST_CACHE_VALUES = frozenset({"0", "false", "off"})
HOST_CACHE_ENV_KEYS = ("B70_HOST_CACHE_MB", "B70_HOST_CACHE_SOURCE", "B70_HOST_CACHE_PLANNER_MB")
INKLING_SNAPSHOT_ARCHS = frozenset({"inkling2", "inkling2_loop"})
_C_ATOI_PREFIX_RE = re.compile(r"^[ \t\n\v\f\r]*([+-]?[0-9]+)")
# Empirical Inkling-2-Mini reference snapshot geometry calibrated against TurinD8 receipts
# (d5f7063d7c & 047e5d5ee9: 31,680 tok -> 1,229.0 MiB, 63,740 tok -> 2,231.0 MiB, 119,600 tok -> 3,976 MiB).
_INKLING2_MINI_F16_BYTES_PER_TOK = 32768  # 32 KiB/token full-attention F16 KV
_INKLING2_MINI_FIXED_STATE_BYTES = 239 * 1024 * 1024  # SWA/SSM + DFlash-2 tap context base state
_INK_LOG_HELD_RE = re.compile(
    r"\[b70_engine\]\s+cache:\s+(?P<positions>\d+)\s+positions\s+held\s+from\s+.+?"
    r"held_bytes=(?P<held_bytes>\d+)\s+auto_enabled=(?P<auto_enabled>[01])\s+"
    r"auto_limit_bytes=(?P<auto_limit_bytes>\d+)\s+auto_remaining_bytes=(?P<auto_remaining_bytes>\d+)"
)
_INK_LOG_KEPT_RE = re.compile(
    r"\[b70_engine\]\s+snapshot:\s+(?P<positions>\d+)\s+positions\s+kept\s+\((?P<mib>[0-9]+(?:\.[0-9]+)?)\s+MiB,\s+(?P<sec>[0-9]+(?:\.[0-9]+)?)\s+s\)"
)
_INK_LOG_RESTORED_RE = re.compile(
    r"\[b70_engine\]\s+snapshot:\s+(?P<restored>\d+)\s+of\s+(?P<prompt>\d+)\s+prompt\s+positions\s+restored\s+in\s+(?P<sec>[0-9]+(?:\.[0-9]+)?)\s+s"
)
_INK_LOG_SKIP_CAP_RE = re.compile(
    r"\[b70_engine\]\s+snapshot:\s+(?P<positions>\d+)\s+positions\s+not\s+kept\s+"
    r"\((?P<mib>[0-9]+(?:\.[0-9]+)?)\s+MiB(?P<with_held>\s+with\s+the\s+held\s+cache\s+file)?\s+exceeds\s+INK_SNAP_MAX_MB\)"
)
_INK_LOG_SKIP_RES_RE = re.compile(
    r"\[b70_engine\]\s+snapshot:\s+skipped\s+\((?P<positions>\d+)\s+positions,\s+host\s+reservation\s+failed\)"
)


def estimate_inkling_snapshot_bytes(
    ctx_tokens: int,
    *,
    kv: str = "f16",
    include_base_overhead: bool = True,
) -> int | None:
    """Conservative reference estimate of one Inkling-2-Mini snapshot in host RAM (#815).

    Calibrated to native `inkling2_tu.cpp` captures on TurinD8 (`32 KiB/tok` F16 KV + `239 MiB`
    fixed SWA/SSM/DFlash-2 state -> 1,229 MiB @ 31,680 tok, 2,231 MiB @ 63,740 tok, 3,976 MiB @ 119,600 tok).
    Always treated as a lower-bound planning estimate; native `capture_bytes()` remains authoritative.
    """
    if isinstance(ctx_tokens, bool) or not isinstance(ctx_tokens, int) or ctx_tokens <= 0:
        return None
    kv_norm = str(kv or "f16").strip().lower()
    if kv_norm in ("f16", "fp16", ""):
        per_tok = _INKLING2_MINI_F16_BYTES_PER_TOK
    elif kv_norm in ("q8_0", "q8"):
        # Q8_0 stores 34 bytes per 32 elements vs 64 bytes for F16 (~0.53125x).
        per_tok = (_INKLING2_MINI_F16_BYTES_PER_TOK * 34) // 64
    else:
        return None
    base = _INKLING2_MINI_FIXED_STATE_BYTES if include_base_overhead else 0
    return base + ctx_tokens * per_tok


def parse_inkling_snapshot_log_line(line: str) -> dict[str, Any] | None:
    """Parse exact `inkling2_tu.cpp` / `inkling2_cache.hpp` stderr telemetry lines (#815)."""
    if not isinstance(line, str) or "[b70_engine]" not in line:
        return None
    m = _INK_LOG_HELD_RE.search(line)
    if m:
        return {
            "event": "held_file",
            "positions": int(m.group("positions")),
            "held_bytes": int(m.group("held_bytes")),
            "auto_enabled": bool(int(m.group("auto_enabled"))),
            "auto_limit_bytes": int(m.group("auto_limit_bytes")),
            "auto_remaining_bytes": int(m.group("auto_remaining_bytes")),
        }
    m = _INK_LOG_KEPT_RE.search(line)
    if m:
        mib = float(m.group("mib"))
        return {
            "event": "kept",
            "positions": int(m.group("positions")),
            "candidate_mib": mib,
            "candidate_bytes": int(round(mib * 1024 * 1024)),
            "keep_s": float(m.group("sec")),
            "skip_reason": None,
        }
    m = _INK_LOG_RESTORED_RE.search(line)
    if m:
        return {
            "event": "restored",
            "restored_positions": int(m.group("restored")),
            "prompt_positions": int(m.group("prompt")),
            "restore_s": float(m.group("sec")),
        }
    m = _INK_LOG_SKIP_CAP_RE.search(line)
    if m:
        mib = float(m.group("mib"))
        with_held = bool(m.group("with_held"))
        return {
            "event": "skipped",
            "positions": int(m.group("positions")),
            "candidate_mib": mib,
            "candidate_bytes": int(round(mib * 1024 * 1024)),
            "with_held_file": with_held,
            "skip_reason": (
                "exceeds_ink_snap_max_mb_with_held_file" if with_held else "exceeds_ink_snap_max_mb"
            ),
        }
    m = _INK_LOG_SKIP_RES_RE.search(line)
    if m:
        return {
            "event": "skipped",
            "positions": int(m.group("positions")),
            "candidate_mib": None,
            "candidate_bytes": None,
            "with_held_file": False,
            "skip_reason": "host_reservation_failed",
        }
    return None


def plan_inkling_opt_in_snapshot_budget(
    num_replicas: int,
    ctx_tokens: int,
    environ: Mapping[str, str],
    *,
    mem_available_mib: int | None,
    mem_total_mib: int | None = None,
    kv: str = "f16",
    held_bytes_per_replica: int = 0,
    per_replica_worker_overhead_mib: int = 0,
    existing_reserved_mib: int = 0,
    floor_mib: int = DEFAULT_MULTI_REPLICA_FLOOR_MIB,
    swap_used_mib: int = 0,
    baseline_swap_mib: int = 0,
    max_swap_growth_mib: int = 0,
    requested_opt_in_cap_mib: int | None = None,
) -> dict[str, Any]:
    """Conservative offline admission planner for opt-in Inkling F16 snapshot retention (#815).

    Accounts for:
      - `num_replicas` workers (1/2/4/6+)
      - explicit held snapshot file bytes (`held_bytes_per_replica` per replica)
      - transient capture/copy allocation (one candidate snapshot buffer during capture)
      - live `MemAvailable`, host floor (`floor_mib`), worker overhead, and swap growth
      - respects explicit `INK_SNAP=0` / `INK_SNAP_MAX_MB` / `B70_HOST_CACHE` settings without
        ever silently raising defaults or launching a worker.
    """
    if isinstance(num_replicas, bool) or not isinstance(num_replicas, int) or num_replicas < 1:
        raise ValueError(f"num_replicas must be a positive integer, got {num_replicas!r}")
    if isinstance(held_bytes_per_replica, bool) or not isinstance(held_bytes_per_replica, int) or held_bytes_per_replica < 0:
        raise ValueError(f"held_bytes_per_replica must be a non-negative integer, got {held_bytes_per_replica!r}")

    est_bytes = estimate_inkling_snapshot_bytes(ctx_tokens, kv=kv)
    est_mib = (est_bytes + (1024 * 1024) - 1) // (1024 * 1024) if est_bytes is not None else None
    held_mib_per_rep = (held_bytes_per_replica + (1024 * 1024) - 1) // (1024 * 1024)

    eval_env = dict(environ)
    ink_snap_explicit, ink_max_explicit, has_explicit_max = parse_inkling_snap_env(eval_env)
    explicit_disabled = (ink_snap_explicit is False) or (
        not has_explicit_max and is_host_cache_disabled(eval_env)
    )
    opt_in_applied = False
    if requested_opt_in_cap_mib is not None:
        if isinstance(requested_opt_in_cap_mib, bool) or not isinstance(requested_opt_in_cap_mib, int) or requested_opt_in_cap_mib < 1:
            raise ValueError(f"requested_opt_in_cap_mib must be a positive integer, got {requested_opt_in_cap_mib!r}")
        if not explicit_disabled and not has_explicit_max:
            eval_env["INK_SNAP_MAX_MB"] = str(requested_opt_in_cap_mib)
            opt_in_applied = True

    base_plan = plan_multi_replica_host_cache(
        num_replicas=num_replicas,
        environ=eval_env,
        mem_available_mib=mem_available_mib,
        mem_total_mib=mem_total_mib,
        floor_mib=floor_mib,
        per_replica_worker_overhead_mib=per_replica_worker_overhead_mib,
        existing_reserved_mib=existing_reserved_mib,
        swap_used_mib=swap_used_mib,
        baseline_swap_mib=baseline_swap_mib,
        max_swap_growth_mib=max_swap_growth_mib,
        kv=kv,
        ctx_tokens=ctx_tokens,
        arch="inkling2",
        held_snapshot_bytes_per_replica=held_bytes_per_replica,
    )
    msb = dict(base_plan.model_snapshot_budget or {})
    cap_mib = base_plan.per_replica_cap_mib
    # Conservative transient copy allocation: one in-flight candidate snapshot (bounded by cap) per active capture.
    transient_copy_mib = 0 if cap_mib <= 0 else min(cap_mib, est_mib if est_mib is not None else cap_mib)
    # Held files are retained independently of automatic snapshot admission (inkling2_tu.cpp:232).
    aggregate_held_mib = num_replicas * held_mib_per_rep
    # Per-replica retained state + held file fits within max(cap_mib, held_mib_per_rep) for steady state,
    # plus transient_copy_mib during capture/replacement.
    aggregate_steady_mib = num_replicas * max(cap_mib, held_mib_per_rep)
    aggregate_peak_mib = aggregate_steady_mib + transient_copy_mib

    refusal_reason: str | None = None
    admitted = False
    if explicit_disabled or cap_mib == 0:
        admitted = False
        refusal_reason = "snapshots_disabled"
    elif mem_available_mib is None:
        admitted = False
        refusal_reason = "unknown_mem_available"
    else:
        ram_check = compute_host_ram_plan(
            mem_available_mib=mem_available_mib,
            floor_mib=floor_mib,
            warm_ram_budget_mib=0,
            prewarm_ram_mib=num_replicas * per_replica_worker_overhead_mib,
            host_kv_cache_mib=aggregate_peak_mib,
            swap_used_mib=swap_used_mib,
            baseline_swap_mib=baseline_swap_mib,
            max_swap_growth_mib=max_swap_growth_mib,
            existing_reserved_mib=existing_reserved_mib,
        )
        if not ram_check.fits:
            admitted = False
            refusal_reason = (
                "swap_growth_exceeded" if not ram_check.swap_ok else "insufficient_host_ram_headroom"
            )
        elif msb.get("would_exceed_cap"):
            admitted = False
            refusal_reason = str(msb.get("cap_skip_reason") or "estimated_candidate_exceeds_ink_snap_max_mb")
        else:
            admitted = True

    return {
        "admitted": admitted,
        "refusal_reason": refusal_reason,
        "opt_in_applied": opt_in_applied,
        "explicit_disabled": explicit_disabled,
        "explicit_ink_snap_max_mib": ink_max_explicit if has_explicit_max else None,
        "num_replicas": num_replicas,
        "ctx_tokens": ctx_tokens,
        "kv": kv,
        "effective_per_replica_cap_mib": cap_mib,
        "held_bytes_per_replica": held_bytes_per_replica,
        "aggregate_held_mib": aggregate_held_mib,
        "estimated_candidate_bytes": est_bytes,
        "estimated_candidate_mib": est_mib,
        "transient_copy_mib": transient_copy_mib,
        "aggregate_steady_commitment_mib": aggregate_steady_mib,
        "aggregate_peak_commitment_mib": aggregate_peak_mib,
        "mem_available_mib": mem_available_mib,
        "floor_mib": floor_mib,
        "model_snapshot_budget": msb,
        "base_plan": base_plan.to_dict(),
    }


def is_inkling_snapshot_arch(arch: str | None) -> bool:
    """Return True when `arch` uses native Inkling INK_SNAP / INK_SNAP_MAX_MB budgeting."""
    return str(arch or "").strip().lower() in INKLING_SNAPSHOT_ARCHS


def _parse_c_atoi(raw: str) -> int:
    """Match C++ `std::atoi(raw)` prefix parsing (leading C ASCII whitespace, optional sign, base-10 digits)."""
    m = _C_ATOI_PREFIX_RE.match(raw)
    if m is None:
        return 0
    return int(m.group(1))


def parse_inkling_snap_env(
    environ: Mapping[str, str],
) -> tuple[bool | None, int | None, bool]:
    """Inspect explicit Inkling snapshot env vars (`INK_SNAP`, `INK_SNAP_MAX_MB`) verbatim with C++.

    Matches `arcane/src/models/inkling2_cache.hpp:620` and `arcane/src/models/inkling2_tu.cpp:233,395`:
      - `INK_SNAP` unset or `""` -> `ink_snap_explicit = None` (default enabled).
      - `INK_SNAP` non-empty with `std::atoi(v) == 0` -> `ink_snap_explicit = False` (explicitly disabled).
      - `INK_SNAP` non-empty with `std::atoi(v) != 0` -> `ink_snap_explicit = True` (explicitly enabled).
      - `INK_SNAP_MAX_MB` unset or `""` -> `ink_max_mib = None`, `has_explicit_max = False`.
      - `INK_SNAP_MAX_MB` non-empty -> `ink_max_mib = max(1, std::atoi(v))`, `has_explicit_max = True`.
    """
    raw_on = environ.get("INK_SNAP")
    ink_snap_explicit: bool | None = None
    if raw_on is not None and str(raw_on) != "":
        ink_snap_explicit = _parse_c_atoi(str(raw_on)) != 0

    raw_max = environ.get("INK_SNAP_MAX_MB")
    if raw_max is None or str(raw_max) == "":
        return ink_snap_explicit, None, False
    return ink_snap_explicit, max(1, _parse_c_atoi(str(raw_max))), True


def resolve_model_snapshot_env_forwarding(
    environ: Mapping[str, str],
    *,
    arch: str = "",
    resolved_per_replica_mib: int | None = None,
    host_cache_disabled: bool | None = None,
    cap_source: str | None = None,
    expected_auto_caps: tuple[int, ...] | None = None,
) -> tuple[dict[str, str], dict[str, Any] | None]:
    """Forward resolved/clamped `#804` `B70_HOST_CACHE_MB` into model-specific `*_SNAP_MAX_MB` env vars.

    Currently only Inkling (`inkling2`, `inkling2_loop`) uses a separate snapshot cap env var
    (`INK_SNAP_MAX_MB` / `INK_SNAP` in `arcane/src/models/inkling2_tu.cpp` and `inkling2_cache.hpp`).

    Invariants:
      - Non-Inkling architectures return `({}, None)` and never touch `INK_SNAP*`.
      - Explicit user `INK_SNAP_MAX_MB` or explicit disabling `INK_SNAP=0` is NEVER overwritten.
      - Never silently raises defaults above `DEFAULT_HOST_CACHE_MIB` (1024 MiB) when both
        `B70_HOST_CACHE_MB` and `INK_SNAP_MAX_MB` are unset and no `#804` clamp applies.
      - When `B70_HOST_CACHE_MB` is explicitly set (or `#804` auto-clamps downward on multi-replica /
        tight-RAM hosts), forwards `INK_SNAP_MAX_MB=<mib>` (or `INK_SNAP=0` when disabled/clamped to 0,
        because C++ `inkling2_tu.cpp` clamps `INK_SNAP_MAX_MB` with `std::max(1, ...)`).
    """
    arch_norm = str(arch or "").strip().lower()
    if arch_norm not in INKLING_SNAPSHOT_ARCHS:
        return {}, None

    ink_snap_explicit, ink_max_mib, has_explicit_max = parse_inkling_snap_env(environ)
    if ink_snap_explicit is False:
        return {}, {
            "arch": arch_norm,
            "effective_env_var": "INK_SNAP",
            "enabled": False,
            "effective_cap_mib": 0,
            "source": "explicit_ink_snap_disabled",
            "forwarded": False,
        }
    if has_explicit_max and ink_max_mib is not None:
        return {}, {
            "arch": arch_norm,
            "effective_env_var": "INK_SNAP_MAX_MB",
            "enabled": True,
            "effective_cap_mib": ink_max_mib,
            "source": "explicit_ink_snap_max_mb",
            "forwarded": False,
        }

    # INK_SNAP_MAX_MB is unset/empty and INK_SNAP is not explicitly disabling.
    hc_disabled = is_host_cache_disabled(environ) if host_cache_disabled is None else bool(host_cache_disabled)
    parsed_mib, explicit_hc, invalid_err = parse_host_cache_env_mib(
        environ, expected_auto_caps=expected_auto_caps
    )
    if invalid_err is not None and resolved_per_replica_mib is None:
        return {}, {
            "arch": arch_norm,
            "effective_env_var": "INK_SNAP_MAX_MB",
            "enabled": True,
            "effective_cap_mib": DEFAULT_HOST_CACHE_MIB,
            "source": "default",
            "forwarded": False,
        }

    src = cap_source or detect_host_cache_cap_source(environ, expected_auto_caps=expected_auto_caps)
    if hc_disabled:
        eff_mib: int | None = 0
        should_forward = True
    elif resolved_per_replica_mib is not None:
        eff_mib = int(resolved_per_replica_mib)
        should_forward = (
            explicit_hc
            or src in ("planner_auto", EXPLICIT_HOST_CACHE_SOURCE)
            or eff_mib != DEFAULT_HOST_CACHE_MIB
        )
    elif parsed_mib is not None:
        eff_mib = int(parsed_mib)
        should_forward = True
    else:
        eff_mib = None
        should_forward = False

    if not should_forward or eff_mib is None:
        return {}, {
            "arch": arch_norm,
            "effective_env_var": "INK_SNAP_MAX_MB",
            "enabled": True,
            "effective_cap_mib": DEFAULT_HOST_CACHE_MIB,
            "source": "default",
            "forwarded": False,
        }

    if eff_mib <= 0:
        if ink_snap_explicit is True:
            # User explicitly forced INK_SNAP=1; do not clobber explicit INK_SNAP with 0.
            return {}, {
                "arch": arch_norm,
                "effective_env_var": "INK_SNAP",
                "enabled": True,
                "effective_cap_mib": DEFAULT_HOST_CACHE_MIB,
                "source": "explicit_ink_snap_enabled",
                "forwarded": False,
            }
        fwd_src = (
            "forwarded_from_planner_auto_zero"
            if src == "planner_auto" and not explicit_hc and not is_host_cache_disabled(environ)
            else "forwarded_from_b70_host_cache_disabled"
        )
        return {"INK_SNAP": "0"}, {
            "arch": arch_norm,
            "effective_env_var": "INK_SNAP",
            "enabled": False,
            "effective_cap_mib": 0,
            "source": fwd_src,
            "forwarded": True,
        }

    fwd_src = (
        "forwarded_from_planner_auto"
        if src == "planner_auto" and not explicit_hc
        else "forwarded_from_b70_host_cache_mb"
    )
    return {"INK_SNAP_MAX_MB": str(eff_mib)}, {
        "arch": arch_norm,
        "effective_env_var": "INK_SNAP_MAX_MB",
        "enabled": True,
        "effective_cap_mib": eff_mib,
        "source": fwd_src,
        "forwarded": True,
    }


@dataclass(frozen=True)
class KvSnapshotGeometry:
    """Exact per-replica KV snapshot geometry for model-specific host cache sizing (#804)."""

    n_full_layers: int
    kv_dim: int
    n_swa_layers: int = 0
    swa_window: int = 0
    df2_bytes_per_token: int = 0

    def __post_init__(self) -> None:
        for name in ("n_full_layers", "kv_dim", "n_swa_layers", "swa_window", "df2_bytes_per_token"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {val!r}")


def estimate_kv_snapshot_bytes(
    geometry: KvSnapshotGeometry | None,
    kv: str,
    tokens: int,
) -> int | None:
    """Return exact KV snapshot size in bytes for known geometry/KV format, or None when unknown."""
    if geometry is None or isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        return None
    if geometry.kv_dim <= 0 or (geometry.n_full_layers <= 0 and geometry.n_swa_layers <= 0):
        return None
    kv_norm = str(kv or "").strip().lower()
    full_elems = geometry.n_full_layers * tokens * geometry.kv_dim
    swa_rows = min(tokens, geometry.swa_window) if geometry.swa_window > 0 else 0
    swa_elems = geometry.n_swa_layers * swa_rows * geometry.kv_dim
    total_elems = full_elems + swa_elems
    if kv_norm in ("f16", "fp16"):
        # K + V in FP16 (2 bytes per element each).
        kv_bytes = total_elems * 4
    elif kv_norm in ("q8_0", "q8"):
        # 32-element Q8_0 blocks: 32 int8 + 2-byte FP16 scale = 34 bytes per block, for K + V.
        blocks = (total_elems + 31) // 32
        kv_bytes = blocks * 34 * 2
    elif kv_norm == "hybrid":
        # K in FP16 + V in Q8_0.
        k_bytes = total_elems * 2
        v_bytes = ((total_elems + 31) // 32) * 34
        kv_bytes = k_bytes + v_bytes
    else:
        return None
    return kv_bytes + (geometry.df2_bytes_per_token * tokens)


def estimate_deepseek41_kv_snapshot_bytes(
    kv: str,
    tokens: int,
    *,
    ep_ranks: int = 6,
    mirror_ranks: int | None = None,
) -> int | None:
    """Compressed-row lower-bound estimate for DeepSeek-V4.1 MLA KV snapshot bytes across EP ranks.

    LOWER-BOUND ESTIMATE ONLY (not exact total native snapshot bytes):
      - Models compressed MLA rows: source ratios (1, 2, 2, 2) = 2.5 rows/token plus mirror ranks.
      - Default mirror count (2 for EP>=6, 1 for EP==5, 0 for EP<=4) assumes standard placement;
        pass `mirror_ranks` explicitly when placement/mirror mask differs (`dsv41_ep.hpp`).
      - Native `deepseek41_graph.hpp` additionally allocates ~5 MiB SWA window rings, pending rows,
        and DSpark stage rings not included in this compressed-row lower bound.
      - EP=6 FP4 lower bound: 4.5 * 356 = 1,602 B/token (~770 MiB @ 504K, ~1,526 MiB @ 999K).
      - EP=6 F16 lower bound: 4.5 * 1280 = 5,760 B/token.
      - EP<=4 FP4 lower bound: 2.5 * 356 = 890 B/token.
    Returns None honestly for unknown KV formats or invalid inputs.
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        return None
    if isinstance(ep_ranks, bool) or not isinstance(ep_ranks, int) or ep_ranks < 1:
        return None
    if mirror_ranks is not None:
        if isinstance(mirror_ranks, bool) or not isinstance(mirror_ranks, int) or mirror_ranks < 0:
            return None
        mirrors = mirror_ranks
    else:
        mirrors = 2 if ep_ranks >= 6 else (1 if ep_ranks == 5 else 0)
    kv_norm = str(kv or "").strip().lower()
    if kv_norm == "fp4":
        row_bytes = _DSV41_FP4_ROW_BYTES
    elif kv_norm in ("f16", "fp16"):
        row_bytes = _DSV41_F16_ROW_BYTES
    else:
        return None
    # (2.5 + mirrors) * row_bytes * tokens == ((5 + 2 * mirrors) * row_bytes * tokens) // 2
    return ((5 + 2 * mirrors) * row_bytes * tokens) // 2


def plan_deepseek41_host_cache_sizing(
    environ: Mapping[str, str],
    *,
    ctx_tokens: int,
    kv: str,
    ep_ranks: int = 6,
    mirror_ranks: int | None = None,
    mem_available_mib: int | None,
    mem_total_mib: int | None = None,
    floor_mib: int = DEFAULT_MULTI_REPLICA_FLOOR_MIB,
    per_replica_worker_overhead_mib: int = 0,
    existing_reserved_mib: int = 0,
    swap_used_mib: int = 0,
    baseline_swap_mib: int = 0,
    max_swap_growth_mib: int = 0,
) -> tuple[MultiReplicaHostCachePlan, dict[str, str]]:
    """Advisory-only host-cache sizing check for DeepSeek-V4.1 ultra-long FP4 contexts (#804 / Wave EP).

    NEVER silently auto-raises `B70_HOST_CACHE_MB` from pre-launch `MemAvailable` alone, because
    model launch/prewarm consumes host RAM before KV snapshots are saved and native allocation
    pressure is not yet governed by runtime atomic admission.
    When `kv == "fp4"` and `ctx_tokens >= 1048576` with `B70_HOST_CACHE_MB` unset, keeps the safe
    default cap (1024 MiB) and emits a structured advisory comparing the compressed-row lower-bound
    snapshot size against the default cap, with explicit opt-in guidance (`B70_HOST_CACHE_MB=2048`
    after confirming post-startup headroom, or `B70_HOST_CACHE_MB=0` to serve cold).
    Always honors explicit `B70_HOST_CACHE_MB` / `B70_HOST_CACHE` settings verbatim and returns `{}`
    for auto-env.
    """
    est_bytes = estimate_deepseek41_kv_snapshot_bytes(
        kv, ctx_tokens, ep_ranks=ep_ranks, mirror_ranks=mirror_ranks,
    )
    est_mib = (est_bytes + _MIB - 1) // _MIB if est_bytes is not None else None
    est_basis = "compressed_row_lower_bound" if est_bytes is not None else None
    kv_norm = str(kv or "").strip().lower()

    base = plan_multi_replica_host_cache(
        num_replicas=1,
        environ=environ,
        mem_available_mib=mem_available_mib,
        mem_total_mib=mem_total_mib,
        floor_mib=floor_mib,
        per_replica_worker_overhead_mib=per_replica_worker_overhead_mib,
        existing_reserved_mib=existing_reserved_mib,
        swap_used_mib=swap_used_mib,
        baseline_swap_mib=baseline_swap_mib,
        max_swap_growth_mib=max_swap_growth_mib,
    )
    explicit_override = base.explicit_override
    invalid_err = base.invalid_env_error

    combined_warn = base.warning
    if not explicit_override and invalid_err is None and kv_norm == "fp4" and ctx_tokens >= 1048576:
        target_mib = DEEPSEEK41_1M_FP4_HOST_CACHE_MIB
        probe = plan_multi_replica_host_cache(
            num_replicas=1,
            environ={"B70_HOST_CACHE_MB": str(target_mib)},
            mem_available_mib=mem_available_mib,
            mem_total_mib=mem_total_mib,
            floor_mib=floor_mib,
            per_replica_worker_overhead_mib=per_replica_worker_overhead_mib,
            existing_reserved_mib=existing_reserved_mib,
            swap_used_mib=swap_used_mib,
            baseline_swap_mib=baseline_swap_mib,
            max_swap_growth_mib=max_swap_growth_mib,
        )
        snap_desc = (
            f">={est_mib} MiB compressed-row lower bound (excluding SWA/pending/DSpark rings and placement mirrors)"
            if est_mib is not None
            else ">=1,526 MiB compressed-row lower bound (excluding SWA/pending/DSpark rings and placement mirrors)"
        )
        if mem_available_mib is None:
            headroom_note = "MemAvailable is unknown"
        elif probe.fits:
            headroom_note = (
                f"pre-launch MemAvailable={mem_available_mib} MiB (usable={probe.usable_mib} MiB before worker startup/prewarm)"
            )
        else:
            headroom_note = (
                f"MemAvailable={mem_available_mib} MiB (usable={probe.usable_mib} MiB < {target_mib} MiB target)"
            )
        advisory = (
            f"Advisory: DeepSeek-V4.1 1M FP4 KV snapshot needs {snap_desc} (EP={ep_ranks}), exceeding the default "
            f"{base.per_replica_cap_mib} MiB host-cache cap (1M warm KV restore will oversize-skip). "
            f"Kept safe default without auto-raising B70_HOST_CACHE_MB ({headroom_note}; model launch/prewarm consumes host RAM before snapshot save). "
            f"To opt in after confirming post-startup headroom, set B70_HOST_CACHE_MB={target_mib} explicitly, or B70_HOST_CACHE_MB=0 to serve cold."
        )
        combined_warn = f"{base.warning} {advisory}" if base.warning else advisory

    enriched = MultiReplicaHostCachePlan(
        num_replicas=base.num_replicas,
        per_replica_cap_mib=base.per_replica_cap_mib,
        aggregate_cap_mib=base.aggregate_cap_mib,
        explicit_override=base.explicit_override,
        mem_available_mib=base.mem_available_mib,
        mem_total_mib=base.mem_total_mib,
        floor_mib=base.floor_mib,
        per_replica_worker_overhead_mib=base.per_replica_worker_overhead_mib,
        existing_reserved_mib=base.existing_reserved_mib,
        resident_cache_mib=base.resident_cache_mib,
        uncommitted_cache_mib=base.uncommitted_cache_mib,
        usable_mib=base.usable_mib,
        headroom_after_cap_mib=base.headroom_after_cap_mib,
        recommended_aggregate_cache_mib=base.recommended_aggregate_cache_mib,
        recommended_per_replica_cap_mib=base.recommended_per_replica_cap_mib,
        fits=base.fits,
        swap_ok=base.swap_ok,
        unsafe=base.unsafe,
        status=base.status,
        warning=combined_warn,
        invalid_env_error=base.invalid_env_error,
        estimated_snapshot_bytes_per_replica=est_bytes,
        estimated_snapshot_basis=est_basis,
        estimated_snapshot_is_lower_bound=est_bytes is not None,
        budget_scope=base.budget_scope,
        evaluated_at_utc=base.evaluated_at_utc,
        cap_source=base.cap_source,
        ram_plan=base.ram_plan,
    )
    return enriched, {}


_AUTO_HOST_CACHE_SOURCES = frozenset({"auto", "planner_auto", "default_auto"})
EXPLICIT_HOST_CACHE_SOURCE = "user_explicit"
HOST_CACHE_PLANNER_MB_ENV = "B70_HOST_CACHE_PLANNER_MB"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_host_cache_disabled(environ: Mapping[str, str]) -> bool:
    """Return True iff B70_HOST_CACHE disables caching under native xe2_host_cache.hpp rules.

    Matches `xe2_host_cache.hpp:parse_host_cache_env()` verbatim: only exact lowercased
    `"0"`, `"false"`, or `"off"` (no whitespace stripping, no `"no"` alias) disable caching.
    """
    raw_flag = environ.get("B70_HOST_CACHE")
    if raw_flag is None:
        return False
    return str(raw_flag).lower() in _DISABLE_HOST_CACHE_VALUES


def _is_planner_auto_env(
    environ: Mapping[str, str],
    raw_mb: str,
    *,
    expected_auto_caps: tuple[int, ...] | None = None,
) -> bool:
    """Return True only when B70_HOST_CACHE_SOURCE marks planner_auto AND the cap wasn't overridden in env.

    Seals #804 / Wave EV 4b edge case:
      1. When `B70_HOST_CACHE_PLANNER_MB` is recorded alongside `B70_HOST_CACHE_SOURCE=planner_auto`,
         any mismatch with `B70_HOST_CACHE_MB` (or malformed planner tag) immediately resolves to
         `user_explicit`, while unchanged planner_auto children stay `planner_auto`.
      2. When `B70_HOST_CACHE_SOURCE=planner_auto` is inherited WITHOUT `B70_HOST_CACHE_PLANNER_MB`
         and `expected_auto_caps` is known, a value matching neither expected automatic default
         resolves to `user_explicit`.
    """
    raw_source = str(environ.get("B70_HOST_CACHE_SOURCE", "")).strip().lower()
    if raw_source not in _AUTO_HOST_CACHE_SOURCES:
        return False
    raw_planner_mb = str(environ.get(HOST_CACHE_PLANNER_MB_ENV, "")).strip()
    if raw_planner_mb != "":
        if _UINT_RE.fullmatch(raw_planner_mb) is None:
            return False
        return int(raw_mb) == int(raw_planner_mb)
    if expected_auto_caps is not None:
        return int(raw_mb) in expected_auto_caps
    return True


def _parse_c_strtoll_base10(raw: str) -> tuple[int | None, str | None]:
    """Parse a non-empty string identically to C++ `std::strtoll(raw, &end, 10)` (`errno == 0 && *end == '\\0'`).

    Accepts leading C-locale ASCII whitespace (`' '`, `'\\t'`, `'\\n'`, `'\\v'`, `'\\f'`, `'\\r'`)
    and optional `'+'`/`'-'` sign; rejects trailing whitespace/characters and signed 64-bit overflow
    outside `[-(2**63), 2**63 - 1]` without tripping Python's `int_max_str_digits` limit (#804).
    """
    m = _C_STRTOLL_BASE10_RE.fullmatch(raw)
    if m is None:
        return None, "syntax"
    sign, digits = m.group(1), m.group(2)
    stripped = digits.lstrip("0") or "0"
    if len(stripped) > 20:
        return None, "overflow"
    val = int(stripped)
    if sign == "-":
        val = -val
    if val < _LLONG_MIN or val > _LLONG_MAX:
        return None, "overflow"
    return val, None


def detect_host_cache_cap_source(
    environ: Mapping[str, str],
    *,
    expected_auto_caps: tuple[int, ...] | None = None,
) -> str:
    """Classify host-cache cap origin as 'default', 'planner_auto', or 'user_explicit'.

    Matches native `xe2_host_cache.hpp:parse_host_cache_env()` parsing verbatim (#804):
      - `B70_HOST_CACHE` disables only on exact lowercased `"0"`, `"false"`, `"off"` (no strip).
      - `B70_HOST_CACHE_MB` unset or exact `""` is `'default'`.
      - Non-empty `B70_HOST_CACHE_MB` is parsed via exact C++ `std::strtoll(..., 10)` rules;
        planner-emitted caps are canonical unsigned decimal strings matching `B70_HOST_CACHE_PLANNER_MB`
        (or `expected_auto_caps` when untagged). Signed/leading-whitespace/negative/invalid/overflow
        values always resolve to `'user_explicit'`.
      - Setting `B70_HOST_CACHE_SOURCE="user_explicit"` or changing `B70_HOST_CACHE_MB` away from
        `B70_HOST_CACHE_PLANNER_MB` resolves immediately to `'user_explicit'`.
    """
    if is_host_cache_disabled(environ):
        return EXPLICIT_HOST_CACHE_SOURCE
    raw_mb_val = environ.get("B70_HOST_CACHE_MB")
    if raw_mb_val is None or str(raw_mb_val) == "":
        return "default"
    raw_mb = str(raw_mb_val)
    parsed, err = _parse_c_strtoll_base10(raw_mb)
    if err is not None or parsed is None or parsed < 0 or _UINT_RE.fullmatch(raw_mb) is None:
        return EXPLICIT_HOST_CACHE_SOURCE
    return (
        "planner_auto"
        if _is_planner_auto_env(environ, raw_mb, expected_auto_caps=expected_auto_caps)
        else EXPLICIT_HOST_CACHE_SOURCE
    )


def parse_host_cache_env_mib(
    environ: Mapping[str, str],
    *,
    expected_auto_caps: tuple[int, ...] | None = None,
) -> tuple[int | None, bool, str | None]:
    """Parse B70_HOST_CACHE and B70_HOST_CACHE_MB strictly in lockstep with xe2_host_cache.hpp (#804).

    Returns `(per_replica_mib_or_none, explicit_override, invalid_error)`.
    - Exact `B70_HOST_CACHE` in `{"0", "false", "off"}` (case-insensitive, no strip) returns `(0, True, None)`.
    - Absent or exact empty `B70_HOST_CACHE_MB=""` returns `(None, False, None)` (treated as unset).
    - Valid base-10 64-bit signed `strtoll` inputs (accepting leading ASCII C-whitespace and optional
      `+`/`-` sign, rejecting trailing spaces/garbage and `long long` overflow) match native C++:
      * `parsed <= 0` (including `0`, `+0`, `-0`, `-1`, `-9223372036854775808`) disables caching `(0, ...)`.
      * `parsed > 0` (up to `LLONG_MAX = 9223372036854775807`) returns `(parsed, ...)`.
    - Syntax errors (`"   "`, `"448 "`, `"abc"`, `"1_024"`, `"1024M"`, Unicode spaces) and signed
      64-bit `long long` overflow (`9223372036854775808`, `-9223372036854775809`) return
      `(None, True, error_message)` (native workers fall back to 1024 MiB).
    - When `B70_HOST_CACHE_SOURCE` is `"planner_auto"`, `"default_auto"`, or `"auto"`, a canonical
      unsigned `B70_HOST_CACHE_MB` reports `explicit_override=False` only while it matches
      `B70_HOST_CACHE_PLANNER_MB` (or `expected_auto_caps` when untagged).
    """
    if is_host_cache_disabled(environ):
        return 0, True, None
    if "B70_HOST_CACHE_MB" not in environ:
        return None, False, None
    raw_mb = str(environ["B70_HOST_CACHE_MB"])
    if raw_mb == "":
        return None, False, None
    parsed, err = _parse_c_strtoll_base10(raw_mb)
    if err is not None or parsed is None:
        return (
            None,
            True,
            f"Invalid B70_HOST_CACHE_MB={raw_mb!r}; expected 64-bit base-10 integer MiB "
            f"(native workers default to {DEFAULT_HOST_CACHE_MIB} MiB)",
        )
    is_canonical_auto = (
        parsed >= 0
        and _UINT_RE.fullmatch(raw_mb) is not None
        and _is_planner_auto_env(environ, raw_mb, expected_auto_caps=expected_auto_caps)
    )
    if parsed <= 0:
        return 0, (not is_canonical_auto), None
    return parsed, (not is_canonical_auto), None


def normalize_host_cache_env(
    environ: Mapping[str, str],
    *,
    auto_cap_mib: int | None = None,
    expected_auto_caps: tuple[int, ...] | None = None,
) -> dict[str, str]:
    """Atomically normalize B70_HOST_CACHE_MB, B70_HOST_CACHE_SOURCE, and B70_HOST_CACHE_PLANNER_MB (#804).

    Guarantees planner/health and spawned child worker environments stay 100% in lockstep:
      - Exact empty `B70_HOST_CACHE_MB=""` is treated identically to unset (never left as `""`
        when planner auto-clamp applies, and never leaking stale `user_explicit` / planner tags).
      - Auto caps are injected ONLY when `auto_cap_mib is not None`, cache is not disabled, and
        `B70_HOST_CACHE_MB` is unset or `""`, overwriting all 3 fields atomically.
      - When `B70_HOST_CACHE_MB` is unset or `""` and `auto_cap_mib is None`, scrubs stale
        `B70_HOST_CACHE_MB=""`, `B70_HOST_CACHE_SOURCE`, and `B70_HOST_CACHE_PLANNER_MB`.
      - When `B70_HOST_CACHE_MB` is explicitly set (valid or invalid), preserves it verbatim
        and scrubs any stale `B70_HOST_CACHE_PLANNER_MB` / stale auto source tag on user overrides.
    """
    out = dict(environ)
    if is_host_cache_disabled(out):
        if out.get("B70_HOST_CACHE_MB") == "":
            out.pop("B70_HOST_CACHE_MB", None)
        out.pop(HOST_CACHE_PLANNER_MB_ENV, None)
        if str(out.get("B70_HOST_CACHE_SOURCE", "")).strip().lower() in _AUTO_HOST_CACHE_SOURCES:
            out.pop("B70_HOST_CACHE_SOURCE", None)
        return out

    raw_mb_val = out.get("B70_HOST_CACHE_MB")
    if raw_mb_val is None or str(raw_mb_val) == "":
        if auto_cap_mib is not None:
            cap_str = str(int(auto_cap_mib))
            out["B70_HOST_CACHE_MB"] = cap_str
            out["B70_HOST_CACHE_SOURCE"] = "planner_auto"
            out[HOST_CACHE_PLANNER_MB_ENV] = cap_str
        else:
            out.pop("B70_HOST_CACHE_MB", None)
            out.pop("B70_HOST_CACHE_SOURCE", None)
            out.pop(HOST_CACHE_PLANNER_MB_ENV, None)
        return out

    raw_mb = str(raw_mb_val)
    src = detect_host_cache_cap_source(out, expected_auto_caps=expected_auto_caps)
    if src == "planner_auto":
        out["B70_HOST_CACHE_SOURCE"] = "planner_auto"
        # Preserve an existing valid B70_HOST_CACHE_PLANNER_MB, never fabricate one from an untagged env.
    else:
        out.pop(HOST_CACHE_PLANNER_MB_ENV, None)
        if str(out.get("B70_HOST_CACHE_SOURCE", "")).strip().lower() in _AUTO_HOST_CACHE_SOURCES:
            out.pop("B70_HOST_CACHE_SOURCE", None)
    return out


def default_multi_replica_host_cache_mib(
    num_replicas: int,
    mem_total_mib: int | None,
    *,
    default_unscaled_mib: int = DEFAULT_HOST_CACHE_MIB,
    mem_available_mib: int | None = None,
    floor_mib: int = DEFAULT_MULTI_REPLICA_FLOOR_MIB,
    per_replica_worker_overhead_mib: int = 0,
    existing_reserved_mib: int = 0,
) -> int:
    """Compute safe automatic per-replica host KV cache cap when B70_HOST_CACHE_MB is unset (#804).

    Legacy default scales on <32 GiB hosts with N>=2 replicas (`min(448, max(256, (total//5)//N))`),
    else `default_unscaled_mib` (1024 MiB). When `mem_available_mib` is known, clamps strictly
    downward to `min(legacy_default, floor(remaining_prelaunch_headroom / N))` (0 allowed when
    available RAM is at or below `floor_mib + existing_reserved_mib + N * overhead`). Never raises
    above the legacy default and never alters explicit user overrides.
    """
    if isinstance(num_replicas, bool) or not isinstance(num_replicas, int) or num_replicas < 1:
        raise ValueError(f"num_replicas must be a positive integer, got {num_replicas!r}")
    if num_replicas >= 2 and mem_total_mib is not None and mem_total_mib < 32768:
        legacy = min(448, max(256, (mem_total_mib // 5) // num_replicas))
    else:
        legacy = default_unscaled_mib
    if mem_available_mib is None:
        return legacy
    remaining_prelaunch = max(
        0,
        mem_available_mib - floor_mib - existing_reserved_mib - (num_replicas * per_replica_worker_overhead_mib),
    )
    return min(legacy, remaining_prelaunch // num_replicas)


@dataclass(frozen=True)
class MultiReplicaHostCachePlan:
    """Aggregate multi-replica host KV cache budget built on `HostRamPlan` (#804).

    Distinguishes already-resident cache pages (`resident_cache_mib`, already subtracted from
    `MemAvailable`) from uncommitted future cache growth (`uncommitted_cache_mib`), so resident
    pages are never double-counted against `MemAvailable`. Never silently mutates an explicit
    user `B70_HOST_CACHE_MB` cap.
    """

    num_replicas: int
    per_replica_cap_mib: int
    aggregate_cap_mib: int
    explicit_override: bool
    mem_available_mib: int | None
    mem_total_mib: int | None
    floor_mib: int
    per_replica_worker_overhead_mib: int
    existing_reserved_mib: int
    resident_cache_mib: int
    uncommitted_cache_mib: int
    usable_mib: int | None
    headroom_after_cap_mib: int | None
    recommended_aggregate_cache_mib: int | None
    recommended_per_replica_cap_mib: int | None
    fits: bool | None
    swap_ok: bool | None
    unsafe: bool
    status: str  # "disabled" | "invalid_config" | "unknown_headroom" | "unsafe" | "ok"
    warning: str | None
    invalid_env_error: str | None = None
    estimated_snapshot_bytes_per_replica: int | None = None
    estimated_snapshot_basis: str | None = None
    estimated_snapshot_is_lower_bound: bool = False
    budget_scope: str = "startup_plan"
    evaluated_at_utc: str = ""
    cap_source: str = "default"
    ram_plan: HostRamPlan | None = None
    model_snapshot_budget: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "budget_scope": self.budget_scope,
            "evaluated_at_utc": self.evaluated_at_utc,
            "cap_source": self.cap_source,
            "num_replicas": self.num_replicas,
            "per_replica_cap_mib": self.per_replica_cap_mib,
            "aggregate_cap_mib": self.aggregate_cap_mib,
            "explicit_override": self.explicit_override,
            "mem_available_mib": self.mem_available_mib,
            "mem_total_mib": self.mem_total_mib,
            "floor_mib": self.floor_mib,
            "per_replica_worker_overhead_mib": self.per_replica_worker_overhead_mib,
            "existing_reserved_mib": self.existing_reserved_mib,
            "resident_cache_mib": self.resident_cache_mib,
            "uncommitted_cache_mib": self.uncommitted_cache_mib,
            "usable_mib": self.usable_mib,
            "headroom_after_cap_mib": self.headroom_after_cap_mib,
            "recommended_aggregate_cache_mib": self.recommended_aggregate_cache_mib,
            "recommended_per_replica_cap_mib": self.recommended_per_replica_cap_mib,
            "fits": self.fits,
            "swap_ok": self.swap_ok,
            "unsafe": self.unsafe,
            "status": self.status,
            "warning": self.warning,
            "invalid_env_error": self.invalid_env_error,
            "estimated_snapshot_bytes_per_replica": self.estimated_snapshot_bytes_per_replica,
            "estimated_snapshot_basis": self.estimated_snapshot_basis,
            "estimated_snapshot_is_lower_bound": self.estimated_snapshot_is_lower_bound,
            "ram_plan": self.ram_plan.to_dict() if self.ram_plan is not None else None,
        }
        if self.model_snapshot_budget is not None:
            out["model_snapshot_budget"] = dict(self.model_snapshot_budget)
        return out


def plan_multi_replica_host_cache(
    num_replicas: int,
    environ: Mapping[str, str],
    *,
    mem_available_mib: int | None,
    mem_total_mib: int | None = None,
    floor_mib: int = DEFAULT_MULTI_REPLICA_FLOOR_MIB,
    per_replica_worker_overhead_mib: int = 0,
    existing_reserved_mib: int = 0,
    resident_cache_mib: int = 0,
    swap_used_mib: int = 0,
    baseline_swap_mib: int = 0,
    max_swap_growth_mib: int = 0,
    snapshot_geometry: KvSnapshotGeometry | None = None,
    kv: str = "",
    ctx_tokens: int = 0,
    default_unscaled_per_replica_mib: int = DEFAULT_HOST_CACHE_MIB,
    arch: str = "",
    held_snapshot_bytes_per_replica: int = 0,
) -> MultiReplicaHostCachePlan:
    """Budget explicit or default per-replica B70_HOST_CACHE_MB across `num_replicas` against live MemAvailable.

    Reuses `compute_host_ram_plan()` directly so single- and multi-replica admission share one
    consistent MemAvailable/floor/uncommitted-reservation/swap model (#804).
    """
    if isinstance(num_replicas, bool) or not isinstance(num_replicas, int) or num_replicas < 1:
        raise ValueError(f"num_replicas must be a positive integer, got {num_replicas!r}")
    for name, val in (
        ("floor_mib", floor_mib),
        ("per_replica_worker_overhead_mib", per_replica_worker_overhead_mib),
        ("existing_reserved_mib", existing_reserved_mib),
        ("resident_cache_mib", resident_cache_mib),
        ("swap_used_mib", swap_used_mib),
        ("baseline_swap_mib", baseline_swap_mib),
        ("max_swap_growth_mib", max_swap_growth_mib),
        ("default_unscaled_per_replica_mib", default_unscaled_per_replica_mib),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    if mem_available_mib is not None and (
        isinstance(mem_available_mib, bool) or not isinstance(mem_available_mib, int) or mem_available_mib < 0
    ):
        raise ValueError(f"mem_available_mib must be None or a non-negative integer, got {mem_available_mib!r}")
    if mem_total_mib is not None and (
        isinstance(mem_total_mib, bool) or not isinstance(mem_total_mib, int) or mem_total_mib < 0
    ):
        raise ValueError(f"mem_total_mib must be None or a non-negative integer, got {mem_total_mib!r}")

    evaluated_at_utc = _utc_now_iso()
    legacy_default = default_multi_replica_host_cache_mib(
        num_replicas, mem_total_mib, default_unscaled_mib=default_unscaled_per_replica_mib
    )
    auto_clamped_default = default_multi_replica_host_cache_mib(
        num_replicas,
        mem_total_mib,
        default_unscaled_mib=default_unscaled_per_replica_mib,
        mem_available_mib=mem_available_mib,
        floor_mib=floor_mib,
        per_replica_worker_overhead_mib=per_replica_worker_overhead_mib,
        existing_reserved_mib=existing_reserved_mib,
    )
    expected_auto_caps = (legacy_default, auto_clamped_default)
    cap_source = detect_host_cache_cap_source(environ, expected_auto_caps=expected_auto_caps)
    parsed_mib, explicit_override, invalid_err = parse_host_cache_env_mib(
        environ, expected_auto_caps=expected_auto_caps
    )
    if invalid_err is not None:
        # Native C++ workers fall back to DEFAULT_HOST_CACHE_MIB (1024 MiB) when B70_HOST_CACHE_MB is invalid.
        per_replica_cap = default_unscaled_per_replica_mib
    elif parsed_mib is not None:
        per_replica_cap = parsed_mib
    else:
        per_replica_cap = auto_clamped_default
        if per_replica_cap < legacy_default:
            cap_source = "planner_auto"

    model_snap_budget: dict[str, Any] | None = None
    cap_env_label = "B70_HOST_CACHE_MB"
    if is_inkling_snapshot_arch(arch):
        ink_snap_explicit, ink_max_mib, has_explicit_max = parse_inkling_snap_env(environ)
        if ink_snap_explicit is False:
            per_replica_cap = 0
            explicit_override = True
            cap_source = EXPLICIT_HOST_CACHE_SOURCE
            invalid_err = None
            cap_env_label = "INK_SNAP"
            _, model_snap_budget = resolve_model_snapshot_env_forwarding(
                environ, arch=arch, expected_auto_caps=expected_auto_caps,
            )
        elif has_explicit_max and ink_max_mib is not None:
            per_replica_cap = ink_max_mib
            explicit_override = True
            cap_source = EXPLICIT_HOST_CACHE_SOURCE
            invalid_err = None
            cap_env_label = "INK_SNAP_MAX_MB"
            _, model_snap_budget = resolve_model_snapshot_env_forwarding(
                environ, arch=arch, expected_auto_caps=expected_auto_caps,
            )
        else:
            hc_disabled_eff = invalid_err is None and per_replica_cap == 0
            _, model_snap_budget = resolve_model_snapshot_env_forwarding(
                environ,
                arch=arch,
                resolved_per_replica_mib=(None if invalid_err is not None else per_replica_cap),
                host_cache_disabled=hc_disabled_eff,
                cap_source=cap_source,
                expected_auto_caps=expected_auto_caps,
            )
            if model_snap_budget is not None and model_snap_budget.get("source") == "explicit_ink_snap_enabled":
                per_replica_cap = default_unscaled_per_replica_mib
                explicit_override = True
                cap_source = EXPLICIT_HOST_CACHE_SOURCE
                cap_env_label = "INK_SNAP"
            else:
                cap_env_label = "INK_SNAP_MAX_MB"
        if model_snap_budget is not None:
            held_b = max(0, int(held_snapshot_bytes_per_replica))
            cap_bytes = max(0, int(per_replica_cap)) * 1024 * 1024
            ink_est_bytes = estimate_inkling_snapshot_bytes(ctx_tokens, kv=kv or "f16")
            if not model_snap_budget.get("enabled", True) or cap_bytes == 0:
                would_exceed = True if ink_est_bytes is not None else False
                skip_reason: str | None = "disabled_via_ink_snap"
            elif ink_est_bytes is not None:
                if ink_est_bytes + held_b > cap_bytes:
                    would_exceed = True
                    skip_reason = (
                        "estimated_candidate_plus_held_exceeds_ink_snap_max_mb"
                        if held_b > 0
                        else "estimated_candidate_exceeds_ink_snap_max_mb"
                    )
                else:
                    would_exceed = False
                    skip_reason = None
            else:
                would_exceed = False
                skip_reason = None
            held_mib = (held_b + (1024 * 1024) - 1) // (1024 * 1024)
            model_snap_budget = dict(model_snap_budget)
            model_snap_budget.update({
                "effective_cap_bytes": cap_bytes,
                "held_bytes_per_replica": held_b,
                "estimated_candidate_bytes": ink_est_bytes,
                "estimated_candidate_mib": (
                    round(ink_est_bytes / (1024.0 * 1024.0), 1) if ink_est_bytes is not None else None
                ),
                "estimated_candidate_basis": (
                    f"inkling2_mini_reference_{(kv or 'f16').strip().lower()}_kv_plus_fixed_state"
                    if ink_est_bytes is not None
                    else None
                ),
                "estimated_candidate_is_lower_bound": bool(ink_est_bytes is not None),
                "would_exceed_cap": would_exceed,
                "cap_skip_reason": skip_reason,
                "aggregate_planned_commitment_mib": num_replicas * max(per_replica_cap, held_mib),
            })

    aggregate_cap = num_replicas * per_replica_cap
    # Already-resident cache pages are already subtracted from MemAvailable; only count uncommitted growth.
    uncommitted_cache = max(0, aggregate_cap - resident_cache_mib)
    est_snap_bytes = estimate_kv_snapshot_bytes(snapshot_geometry, kv, ctx_tokens)

    if invalid_err is None and aggregate_cap == 0:
        usable = max(0, mem_available_mib - floor_mib) if mem_available_mib is not None else None
        headroom = (
            mem_available_mib - floor_mib - existing_reserved_mib - (num_replicas * per_replica_worker_overhead_mib)
            if mem_available_mib is not None
            else None
        )
        return MultiReplicaHostCachePlan(
            num_replicas=num_replicas,
            per_replica_cap_mib=0,
            aggregate_cap_mib=0,
            explicit_override=explicit_override,
            mem_available_mib=mem_available_mib,
            mem_total_mib=mem_total_mib,
            floor_mib=floor_mib,
            per_replica_worker_overhead_mib=per_replica_worker_overhead_mib,
            existing_reserved_mib=existing_reserved_mib,
            resident_cache_mib=resident_cache_mib,
            uncommitted_cache_mib=0,
            usable_mib=usable,
            headroom_after_cap_mib=headroom,
            recommended_aggregate_cache_mib=0,
            recommended_per_replica_cap_mib=0,
            fits=True if mem_available_mib is not None else None,
            swap_ok=True if mem_available_mib is not None else None,
            unsafe=False,
            status="disabled",
            warning=None,
            invalid_env_error=None,
            estimated_snapshot_bytes_per_replica=est_snap_bytes,
            budget_scope="startup_plan",
            evaluated_at_utc=evaluated_at_utc,
            cap_source=cap_source,
            ram_plan=None,
            model_snapshot_budget=model_snap_budget,
        )

    ram_plan: HostRamPlan | None = None
    usable_mib: int | None = None
    headroom_after_cap: int | None = None
    rec_agg: int | None = None
    rec_per_rep: int | None = None
    fits: bool | None = None
    swap_ok: bool | None = None

    if mem_available_mib is not None:
        ram_plan = compute_host_ram_plan(
            mem_available_mib=mem_available_mib,
            floor_mib=floor_mib,
            warm_ram_budget_mib=0,
            prewarm_ram_mib=num_replicas * per_replica_worker_overhead_mib,
            host_kv_cache_mib=uncommitted_cache,
            swap_used_mib=swap_used_mib,
            baseline_swap_mib=baseline_swap_mib,
            max_swap_growth_mib=max_swap_growth_mib,
            existing_reserved_mib=existing_reserved_mib,
        )
        usable_mib = ram_plan.usable_mib
        headroom_after_cap = (
            mem_available_mib
            - floor_mib
            - existing_reserved_mib
            - (num_replicas * per_replica_worker_overhead_mib)
            - uncommitted_cache
        )
        fits = ram_plan.fits
        swap_ok = ram_plan.swap_ok
        if not swap_ok:
            rec_agg = 0
        else:
            rec_agg = min(aggregate_cap, resident_cache_mib + ram_plan.recommended_host_cache_mib)
        rec_per_rep = rec_agg // num_replicas

    warnings: list[str] = []
    if invalid_err is not None:
        warnings.append(invalid_err)

    if mem_available_mib is None:
        status = "invalid_config" if invalid_err is not None else "unknown_headroom"
        unsafe = invalid_err is not None
        if explicit_override and num_replicas >= 2 and invalid_err is None:
            warnings.append(
                f"Multi-replica host KV cache cap is {num_replicas}x{per_replica_cap} = {aggregate_cap} MiB "
                f"(explicit {cap_env_label}={per_replica_cap}), but MemAvailable is unknown; "
                "cannot verify host-RAM headroom before launch."
            )
    elif not fits:
        status = "invalid_config" if invalid_err is not None else "unsafe"
        unsafe = True
        src_note = (
            f"explicit {cap_env_label}={per_replica_cap} (not silently overridden)"
            if explicit_override and invalid_err is None
            else f"effective per-replica cap={per_replica_cap} MiB"
        )
        swap_note = (
            f"; swap growth {ram_plan.swap_growth_mib} MiB exceeds max {max_swap_growth_mib} MiB"
            if ram_plan is not None and not ram_plan.swap_ok
            else ""
        )
        disable_hint = "INK_SNAP=0" if is_inkling_snapshot_arch(arch) else "B70_HOST_CACHE_MB=0"
        warnings.append(
            f"Host KV cache budget exceeds available RAM: {num_replicas} replica(s) x {per_replica_cap} MiB "
            f"= {aggregate_cap} MiB aggregate cap ({src_note}; uncommitted growth={uncommitted_cache} MiB, "
            f"resident={resident_cache_mib} MiB) vs MemAvailable={mem_available_mib} MiB "
            f"(floor={floor_mib} MiB, usable={usable_mib} MiB, headroom={headroom_after_cap} MiB{swap_note}). "
            f"Risk of earlyoom/OOM under multi-turn caching; recommended {cap_env_label}<={rec_per_rep} "
            f"(aggregate<={rec_agg} MiB) or {disable_hint} to serve cold."
        )
    else:
        status = "invalid_config" if invalid_err is not None else "ok"
        unsafe = invalid_err is not None

    return MultiReplicaHostCachePlan(
        num_replicas=num_replicas,
        per_replica_cap_mib=per_replica_cap,
        aggregate_cap_mib=aggregate_cap,
        explicit_override=explicit_override,
        mem_available_mib=mem_available_mib,
        mem_total_mib=mem_total_mib,
        floor_mib=floor_mib,
        per_replica_worker_overhead_mib=per_replica_worker_overhead_mib,
        existing_reserved_mib=existing_reserved_mib,
        resident_cache_mib=resident_cache_mib,
        uncommitted_cache_mib=uncommitted_cache,
        usable_mib=usable_mib,
        headroom_after_cap_mib=headroom_after_cap,
        recommended_aggregate_cache_mib=rec_agg,
        recommended_per_replica_cap_mib=rec_per_rep,
        fits=fits,
        swap_ok=swap_ok,
        unsafe=unsafe,
        status=status,
        warning=" ".join(warnings) if warnings else None,
        invalid_env_error=invalid_err,
        estimated_snapshot_bytes_per_replica=est_snap_bytes,
        budget_scope="startup_plan",
        evaluated_at_utc=evaluated_at_utc,
        cap_source=cap_source,
        ram_plan=ram_plan,
        model_snapshot_budget=model_snap_budget,
    )


@dataclass(frozen=True)
class CacheAdmissionDecision:
    """Outcome of a single concurrent snapshot save admission check (#804)."""

    admitted: bool
    reservation_id: str | None
    reason: str
    replica_id: str
    requested_bytes: int
    uncommitted_growth_bytes: int
    total_resident_bytes: int
    total_uncommitted_bytes: int
    reserved_replaced_bytes: int = 0
    victim_ids: tuple[str, ...] = ()
    ram_plan: HostRamPlan | None = None


@dataclass(frozen=True)
class _PendingSaveReservation:
    """Internal admitted save reservation storing dimensions and locked victims."""

    reservation_id: str
    replica_id: str
    reserved_new_bytes: int
    reserved_replaced_bytes: int
    transient_growth_bytes: int
    victim_ids: tuple[str, ...]
    uses_named_victims: bool
    copy_on_write: bool


class HostCacheAdmissionTracker:
    """Standalone thread-safe Python admission model for shared host-cache accounting (#804).

    Scope note: this is the CPU-side admission model and does NOT intercept native C++ `malloc`
    or engine-internal snapshot allocations on its own; native workers remain independently capped
    until native admission IPC is wired.

    Contract guarantees:
      - Separates already-resident cache bytes (already deducted from `MemAvailable`) from
        in-flight uncommitted snapshot reservations.
      - Stores full reservation dimensions (`reserved_new_bytes`, `reserved_replaced_bytes`,
        `victim_ids`) and enforces exclusive victim ownership so concurrent reservations cannot
        double-book the same victim or anonymous resident bytes.
      - `commit_save()` fails closed (`False`) if the reservation ID is unknown/mismatched,
        `actual_resident_bytes > reserved_new_bytes`, `replaced_bytes > reserved_replaced_bytes`,
        victim IDs mismatch, or post-commit resident bytes would exceed configured caps, releasing
        the reservation and victim locks exactly once on mismatch/abort.
    """

    def __init__(
        self,
        *,
        per_replica_cap_bytes: int | None = None,
        aggregate_cap_bytes: int | None = None,
        floor_mib: int = DEFAULT_MULTI_REPLICA_FLOOR_MIB,
    ) -> None:
        if per_replica_cap_bytes is not None and per_replica_cap_bytes < 0:
            raise ValueError(f"per_replica_cap_bytes must be >= 0, got {per_replica_cap_bytes!r}")
        if aggregate_cap_bytes is not None and aggregate_cap_bytes < 0:
            raise ValueError(f"aggregate_cap_bytes must be >= 0, got {aggregate_cap_bytes!r}")
        if floor_mib < 0:
            raise ValueError(f"floor_mib must be >= 0, got {floor_mib!r}")
        self._per_replica_cap_bytes = per_replica_cap_bytes
        self._aggregate_cap_bytes = aggregate_cap_bytes
        self._floor_mib = floor_mib
        self._lock = threading.Lock()
        self._seq = 0
        self._resident_by_replica: dict[str, int] = {}
        # Named resident entries: entry_id -> (replica_id, resident_bytes)
        self._entries_by_id: dict[str, tuple[str, int]] = {}
        # Exclusive victim locks: victim_id -> reservation_id
        self._locked_victims: dict[str, str] = {}
        # Anonymous (unidentified) replacement bytes currently reserved per replica
        self._reserved_anon_replaced: dict[str, int] = {}
        # reservation_id -> _PendingSaveReservation
        self._pending: dict[str, _PendingSaveReservation] = {}

    def _totals_locked(self) -> tuple[int, int]:
        return (
            sum(self._resident_by_replica.values()),
            sum(p.transient_growth_bytes for p in self._pending.values()),
        )

    def _named_resident_bytes_locked(self, replica_id: str) -> int:
        return sum(vbytes for owner, vbytes in self._entries_by_id.values() if owner == replica_id)

    def _anonymous_resident_bytes_locked(self, replica_id: str) -> int:
        rep_res = self._resident_by_replica.get(replica_id, 0)
        return max(0, rep_res - self._named_resident_bytes_locked(replica_id))

    def _release_reservation_locked(self, reservation_id: str) -> _PendingSaveReservation | None:
        entry = self._pending.pop(reservation_id, None)
        if entry is None:
            return None
        if entry.uses_named_victims:
            for vid in entry.victim_ids:
                if self._locked_victims.get(vid) == reservation_id:
                    self._locked_victims.pop(vid, None)
        elif entry.reserved_replaced_bytes > 0:
            cur = self._reserved_anon_replaced.get(entry.replica_id, 0)
            nxt = max(0, cur - entry.reserved_replaced_bytes)
            if nxt > 0:
                self._reserved_anon_replaced[entry.replica_id] = nxt
            else:
                self._reserved_anon_replaced.pop(entry.replica_id, None)
        return entry

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            res_b, uncomm_b = self._totals_locked()
            named_b = sum(vbytes for _, vbytes in self._entries_by_id.values())
            return {
                "resident_bytes": res_b,
                "named_resident_bytes": named_b,
                "anonymous_resident_bytes": max(0, res_b - named_b),
                "uncommitted_bytes": uncomm_b,
                "pending_saves": len(self._pending),
                "resident_by_replica": dict(self._resident_by_replica),
                "tracked_entries": len(self._entries_by_id),
                "locked_victims": dict(self._locked_victims),
            }

    def try_admit_save(
        self,
        replica_id: str,
        new_bytes: int,
        *,
        replace_existing_bytes: int = 0,
        victim_ids: tuple[str, ...] | list[str] | None = None,
        copy_on_write: bool = True,
        mem_available_mib: int | None,
        other_uncommitted_mib: int = 0,
        swap_used_mib: int = 0,
        baseline_swap_mib: int = 0,
        max_swap_growth_mib: int = 0,
    ) -> CacheAdmissionDecision:
        """Admit or skip a snapshot save under live MemAvailable, swap, victim locks, and caps."""
        if not replica_id:
            raise ValueError("replica_id must be non-empty")
        if isinstance(new_bytes, bool) or not isinstance(new_bytes, int) or new_bytes < 0:
            raise ValueError(f"new_bytes must be a non-negative integer, got {new_bytes!r}")
        if isinstance(replace_existing_bytes, bool) or not isinstance(replace_existing_bytes, int) or replace_existing_bytes < 0:
            raise ValueError(f"replace_existing_bytes must be a non-negative integer, got {replace_existing_bytes!r}")
        if other_uncommitted_mib < 0:
            raise ValueError(f"other_uncommitted_mib must be >= 0, got {other_uncommitted_mib!r}")

        with self._lock:
            total_res, total_uncomm = self._totals_locked()
            rep_res = self._resident_by_replica.get(replica_id, 0)
            rep_pending_net = sum(
                p.reserved_new_bytes - p.reserved_replaced_bytes
                for p in self._pending.values()
                if p.replica_id == replica_id
            )
            agg_pending_net = sum(
                p.reserved_new_bytes - p.reserved_replaced_bytes
                for p in self._pending.values()
            )

            uses_named_victims = victim_ids is not None
            norm_victims: tuple[str, ...] = ()
            if uses_named_victims:
                if replace_existing_bytes > 0:
                    return CacheAdmissionDecision(
                        admitted=False, reservation_id=None, reason="mixed_victim_and_anonymous_replace",
                        replica_id=replica_id, requested_bytes=new_bytes,
                        uncommitted_growth_bytes=0,
                        total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                    )
                v_list = list(victim_ids or ())
                if len(v_list) != len(set(v_list)) or any(not isinstance(v, str) or not v for v in v_list):
                    return CacheAdmissionDecision(
                        admitted=False, reservation_id=None, reason="invalid_victim_ids",
                        replica_id=replica_id, requested_bytes=new_bytes,
                        uncommitted_growth_bytes=0,
                        total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                    )
                victim_sum = 0
                for vid in v_list:
                    meta = self._entries_by_id.get(vid)
                    if meta is None:
                        return CacheAdmissionDecision(
                            admitted=False, reservation_id=None, reason="unknown_victim",
                            replica_id=replica_id, requested_bytes=new_bytes,
                            uncommitted_growth_bytes=0,
                            total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                        )
                    owner, vbytes = meta
                    if owner != replica_id:
                        return CacheAdmissionDecision(
                            admitted=False, reservation_id=None, reason="victim_owner_mismatch",
                            replica_id=replica_id, requested_bytes=new_bytes,
                            uncommitted_growth_bytes=0,
                            total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                        )
                    if vid in self._locked_victims:
                        return CacheAdmissionDecision(
                            admitted=False, reservation_id=None, reason="victim_already_reserved",
                            replica_id=replica_id, requested_bytes=new_bytes,
                            uncommitted_growth_bytes=0,
                            total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                        )
                    victim_sum += vbytes
                norm_victims = tuple(v_list)
                effective_replaced = victim_sum
            else:
                # Named and anonymous pools are strictly disjoint: anonymous replacement may ONLY
                # consume resident bytes outside ALL tracked named entries for this replica.
                anon_resident = self._anonymous_resident_bytes_locked(replica_id)
                anon_already_reserved = self._reserved_anon_replaced.get(replica_id, 0)
                available_to_replace = max(0, anon_resident - anon_already_reserved)
                effective_replaced = min(replace_existing_bytes, available_to_replace)

            # Peak transient growth during copy-on-write allocates `new_bytes` before freeing replaced bytes;
            # steady-state net delta is `new_bytes - effective_replaced`.
            transient_growth = new_bytes if copy_on_write else max(0, new_bytes - effective_replaced)
            post_replica_bytes = rep_res + rep_pending_net + new_bytes - effective_replaced
            post_agg_bytes = total_res + agg_pending_net + new_bytes - effective_replaced

            if self._per_replica_cap_bytes is not None and post_replica_bytes > self._per_replica_cap_bytes:
                return CacheAdmissionDecision(
                    admitted=False, reservation_id=None, reason="exceeds_per_replica_cap",
                    replica_id=replica_id, requested_bytes=new_bytes,
                    uncommitted_growth_bytes=transient_growth,
                    total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                    reserved_replaced_bytes=effective_replaced,
                )
            if self._aggregate_cap_bytes is not None and post_agg_bytes > self._aggregate_cap_bytes:
                return CacheAdmissionDecision(
                    admitted=False, reservation_id=None, reason="exceeds_aggregate_cap",
                    replica_id=replica_id, requested_bytes=new_bytes,
                    uncommitted_growth_bytes=transient_growth,
                    total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                    reserved_replaced_bytes=effective_replaced,
                )

            ram_plan: HostRamPlan | None = None
            if mem_available_mib is None:
                return CacheAdmissionDecision(
                    admitted=False, reservation_id=None, reason="unknown_mem_available",
                    replica_id=replica_id, requested_bytes=new_bytes,
                    uncommitted_growth_bytes=transient_growth,
                    total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                    reserved_replaced_bytes=effective_replaced,
                )

            growth_mib = (transient_growth + _MIB - 1) // _MIB if transient_growth > 0 else 0
            existing_uncomm_mib = (total_uncomm + _MIB - 1) // _MIB if total_uncomm > 0 else 0
            ram_plan = compute_host_ram_plan(
                mem_available_mib=mem_available_mib,
                floor_mib=self._floor_mib,
                warm_ram_budget_mib=0,
                prewarm_ram_mib=0,
                host_kv_cache_mib=growth_mib,
                swap_used_mib=swap_used_mib,
                baseline_swap_mib=baseline_swap_mib,
                max_swap_growth_mib=max_swap_growth_mib,
                existing_reserved_mib=existing_uncomm_mib + other_uncommitted_mib,
            )
            if not ram_plan.fits:
                reason = "swap_growth_exceeded" if not ram_plan.swap_ok else "insufficient_mem_available"
                return CacheAdmissionDecision(
                    admitted=False, reservation_id=None, reason=reason,
                    replica_id=replica_id, requested_bytes=new_bytes,
                    uncommitted_growth_bytes=transient_growth,
                    total_resident_bytes=total_res, total_uncommitted_bytes=total_uncomm,
                    reserved_replaced_bytes=effective_replaced,
                    ram_plan=ram_plan,
                )

            self._seq += 1
            res_id = f"{replica_id}:{self._seq}"
            reservation = _PendingSaveReservation(
                reservation_id=res_id,
                replica_id=replica_id,
                reserved_new_bytes=new_bytes,
                reserved_replaced_bytes=effective_replaced,
                transient_growth_bytes=transient_growth,
                victim_ids=norm_victims,
                uses_named_victims=uses_named_victims,
                copy_on_write=copy_on_write,
            )
            self._pending[res_id] = reservation
            if uses_named_victims:
                for vid in norm_victims:
                    self._locked_victims[vid] = res_id
            elif effective_replaced > 0:
                self._reserved_anon_replaced[replica_id] = (
                    self._reserved_anon_replaced.get(replica_id, 0) + effective_replaced
                )
            total_res2, total_uncomm2 = self._totals_locked()
            return CacheAdmissionDecision(
                admitted=True, reservation_id=res_id, reason="ok",
                replica_id=replica_id, requested_bytes=new_bytes,
                uncommitted_growth_bytes=transient_growth,
                total_resident_bytes=total_res2, total_uncommitted_bytes=total_uncomm2,
                reserved_replaced_bytes=effective_replaced,
                victim_ids=norm_victims,
                ram_plan=ram_plan,
            )

    def commit_save(
        self,
        reservation_id: str,
        actual_resident_bytes: int,
        replaced_bytes: int = 0,
        *,
        entry_id: str | None = None,
        victim_ids: tuple[str, ...] | list[str] | None = None,
    ) -> bool:
        """Convert an admitted save reservation into resident tracking, failing closed on overrun/mismatch.

        Returns True if committed cleanly; returns False (and releases the reservation + victim locks
        exactly once without mutating resident accounting) if the reservation is unknown/mismatched,
        `actual_resident_bytes > reserved_new_bytes`, `replaced_bytes > reserved_replaced_bytes`,
        victims do not match the reserved victim set, or post-commit totals would exceed caps.
        """
        if isinstance(actual_resident_bytes, bool) or not isinstance(actual_resident_bytes, int) or actual_resident_bytes < 0:
            raise ValueError("actual_resident_bytes must be a non-negative integer")
        if isinstance(replaced_bytes, bool) or not isinstance(replaced_bytes, int) or replaced_bytes < 0:
            raise ValueError("replaced_bytes must be a non-negative integer")
        with self._lock:
            entry = self._release_reservation_locked(reservation_id)
            if entry is None:
                return False

            if actual_resident_bytes > entry.reserved_new_bytes:
                return False

            cur_rep = self._resident_by_replica.get(entry.replica_id, 0)
            named_bytes = self._named_resident_bytes_locked(entry.replica_id)
            if named_bytes > cur_rep:
                return False

            if entry.uses_named_victims:
                commit_victims = entry.victim_ids if victim_ids is None else tuple(victim_ids)
                if commit_victims != entry.victim_ids:
                    return False
                # Re-validate every victim still exists and belongs to this replica.
                evict_bytes = 0
                for vid in entry.victim_ids:
                    meta = self._entries_by_id.get(vid)
                    if meta is None or meta[0] != entry.replica_id:
                        return False
                    evict_bytes += meta[1]
                if evict_bytes != entry.reserved_replaced_bytes:
                    return False
                if replaced_bytes and replaced_bytes > evict_bytes:
                    return False
                effective_evicted = evict_bytes
                evicted_named_bytes = evict_bytes
            else:
                if victim_ids is not None:
                    return False
                if replaced_bytes > entry.reserved_replaced_bytes:
                    return False
                # Disjoint pool guard: anonymous commit may NEVER subtract bytes belonging to named entries.
                anon_resident = cur_rep - named_bytes
                if replaced_bytes > anon_resident:
                    return False
                effective_evicted = replaced_bytes
                evicted_named_bytes = 0

            if entry_id is not None:
                if not isinstance(entry_id, str) or not entry_id:
                    return False
                # Reject overwriting an active tracked entry that is not in our evicted victims.
                if entry_id in self._entries_by_id and entry_id not in entry.victim_ids:
                    return False

            if effective_evicted > cur_rep:
                return False
            new_rep = cur_rep - effective_evicted + actual_resident_bytes
            new_named = named_bytes - evicted_named_bytes + (actual_resident_bytes if entry_id is not None else 0)
            if new_named > new_rep:
                return False
            total_res_after = sum(self._resident_by_replica.values()) - cur_rep + new_rep
            if self._per_replica_cap_bytes is not None and new_rep > self._per_replica_cap_bytes:
                return False
            if self._aggregate_cap_bytes is not None and total_res_after > self._aggregate_cap_bytes:
                return False

            for vid in entry.victim_ids:
                self._entries_by_id.pop(vid, None)
            if entry_id is not None:
                self._entries_by_id[entry_id] = (entry.replica_id, actual_resident_bytes)
            self._resident_by_replica[entry.replica_id] = new_rep
            return True

    def release_save(self, reservation_id: str) -> bool:
        """Release an uncommitted reservation & victim locks (idempotent; True iff released now)."""
        with self._lock:
            return self._release_reservation_locked(reservation_id) is not None

    def release_replica(self, replica_id: str) -> None:
        """Drop all resident entries, victim locks, and uncommitted reservations owned by a replica."""
        with self._lock:
            self._resident_by_replica.pop(replica_id, None)
            self._reserved_anon_replaced.pop(replica_id, None)
            stale_res = [rid for rid, p in self._pending.items() if p.replica_id == replica_id]
            for rid in stale_res:
                self._release_reservation_locked(rid)
            stale_entries = [eid for eid, (owner, _) in self._entries_by_id.items() if owner == replica_id]
            for eid in stale_entries:
                self._entries_by_id.pop(eid, None)
                self._locked_victims.pop(eid, None)
