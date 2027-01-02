# SPDX-License-Identifier: MIT-0
"""Standalone Arc Pro B65 Super doctor-disambiguation, ze_loader collision,
Win11 driver verification, and 50x rapid teardown stress harness.

Pure Python 3.12 standard library only (zero external dependencies).

Grounded in:
  - research/spec_b65_super_and_bline_parity_2027.md (Sections 1.1-1.5, 3.2)
  - research/spec_b70_doctor_and_never_oom.md (Sections 0.2, 0.3, 1.1, 1.2)
  - research/intel_xe_community_pulse_jan2027.md (Win11 9261 SHA-512 prefixes,
    OpenVINO 2026.5 #194267, multi-BMG+iGPU #138123)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Collection, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants grounded in project specs
# ---------------------------------------------------------------------------

INTEL_VENDOR_ID = "0x8086"

# Disambiguation thresholds for potential Arc Pro B65 / B65 Super 0xE222 collisions
# (spec_b65_super_and_bline_parity_2027.md Section 1.3).
B65_SUPER_MIN_BOOST_MHZ = 2650
B65_SUPER_MIN_POWER_LIMIT_W = 230
B65_SUPER_RACK_POWER_WARN_W = 250
B65_SUPER_THROTTLE_WARN_MHZ = 2450
B65_SUPER_CANDIDATE_DEVICE_IDS: frozenset[str] = frozenset({"0xe222", "0xe220", "0xe221"})

# Intentionally empty until real retail AIB subsystem dumps (vendor:device) land.
B65_SUPER_KNOWN_SSIDS: frozenset[str] = frozenset()

# Level Zero loader thresholds.
ZE_LOADER_STALE_MAX_MAJOR_MINOR = (1, 32)
ZE_LOADER_TARGET_MIN = (1, 34, 0, 0)
ZE_LOADER_RECOMMENDED = (1, 37, 0, 0)  # Includes #481 Timing Checker & #544 DllMain fix

# Windows 11 driver floors & known hazards (spec_b70_doctor_and_never_oom.md Section 0.3).
WIN11_8629 = (32, 0, 101, 8629)
WIN11_PRO_FLOOR = (32, 0, 101, 8976)
WIN11_9150 = (32, 0, 101, 9150)
WIN11_9175 = (32, 0, 101, 9175)
WIN11_CONSUMER_FLOOR = (32, 0, 101, 9261)
WIN11_9263_BETA = (32, 0, 101, 9263)

# Documented SHA-512 prefixes for Win11 32.0.101.9261 Beta vs WHQL disambiguation.
# NOTE: Full 128-hex reference digests are NOT hardcoded here (prefix stub only).
WIN11_9261_WHQL_SHA512_PREFIX = "002106c0"
WIN11_9261_BETA_SHA512_PREFIX = "6284674a"
WIN11_9261_WHQL_MIN_DATE = "2026-12-08"

# Windows NTSTATUS crash codes (unsigned 32-bit values).
WIN_CRASH_EXIT_CODES: dict[int, str] = {
    0xC0000005: "STATUS_ACCESS_VIOLATION (0xC0000005)",
    0xC00000FD: "STATUS_STACK_OVERFLOW (0xC00000FD)",
    0xC0000135: "STATUS_DLL_NOT_FOUND (0xC0000135)",
    0xC0000139: "STATUS_ENTRYPOINT_NOT_FOUND (0xC0000139)",
    0xC0000142: "STATUS_DLL_INIT_FAILED (0xC0000142)",
    0xC0000374: "STATUS_HEAP_CORRUPTION (0xC0000374)",
    0xC0000409: "STATUS_STACK_BUFFER_OVERRUN / BEX64 (0xC0000409)",
}

# POSIX signals that indicate a crash/abort rather than normal termination.
POSIX_CRASH_SIGNAL_NAMES: dict[int, str] = {}
for _sig_name in ("SIGSEGV", "SIGABRT", "SIGBUS", "SIGILL", "SIGFPE", "SIGTRAP", "SIGSYS"):
    _sig_val = getattr(signal, _sig_name, None)
    if isinstance(_sig_val, int):
        POSIX_CRASH_SIGNAL_NAMES[_sig_val] = _sig_name

DEFAULT_STDERR_CRASH_PATTERNS: tuple[str, ...] = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "runtime error:",
    "Segmentation fault",
    "ZE_RESULT_ERROR_DEVICE_LOST",
    "0x78000013",
    "0xC0000005",
    "0xC0000374",
    "0xC0000409",
    "ze_tracing_layer",
    "194267",
)

_HEX128_RE = re.compile(r"^[0-9a-fA-F]{128}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VER_RE = re.compile(r"(?<!\d)(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?(?!\.\d)")


# ---------------------------------------------------------------------------
# Shared finding & parsing helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str  # "info" | "warn" | "critical"
    component: str
    message: str
    remediation: str
    gpu_bdf: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_version_tuple(raw: str | None) -> tuple[int, int, int, int] | None:
    """Parse a 2-to-4 component version string into a 4-int tuple."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.lower().startswith("v") and len(text) > 1 and text[1].isdigit():
        text = text[1:]
    match = _VER_RE.search(text)
    if not match:
        return None
    nums = [int(g) for g in match.groups() if g is not None]
    while len(nums) < 4:
        nums.append(0)
    return (nums[0], nums[1], nums[2], nums[3])


def normalize_pci_hex(raw: str | None) -> str | None:
    """Normalize a 16-bit PCI vendor/device ID (e.g. 'E222' or '0xE222') to '0xe222'."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
    if not cleaned or not re.fullmatch(r"[0-9a-f]{1,4}", cleaned):
        return None
    return f"0x{int(cleaned, 16):04x}"


def normalize_subsystem_id(raw: str | None) -> str | None:
    """Normalize a PCI subsystem ID (e.g. '1043:1234', '0x1043:0x1234') to 'xxxx:yyyy'."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower().replace("-", ":")
    parts = cleaned.split(":")
    if len(parts) != 2:
        return None
    sub_v = normalize_pci_hex(parts[0])
    sub_d = normalize_pci_hex(parts[1])
    if not sub_v or not sub_d:
        return None
    return f"{sub_v[2:]}:{sub_d[2:]}"


def _format_ver(ver: tuple[int, int, int, int]) -> str:
    return ".".join(str(x) for x in ver)


def _worst_severity_status(findings: Sequence[Finding]) -> str:
    if any(f.severity == "critical" for f in findings):
        return "fail"
    if any(f.severity == "warn" for f in findings):
        return "warn"
    return "ok"


# ---------------------------------------------------------------------------
# (a) Arc Pro B70 / B65 Super / B65 / B60 / B50 / B580 / B570 Identification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BattlemageSkuSpec:
    sku_key: str
    plan_profile: str
    name: str
    arch_target: str
    device_id: str | None
    device_id_candidates: tuple[str, ...]
    xe_core_count: int
    max_clock_mhz: int
    nominal_vram_mib: int
    pin_bw_gbs: int
    tbp_ref_w: int
    pcie_max_gen: int
    pcie_max_width: int
    is_pro: bool
    pci_id_verified: bool
    vram_reserve_y_o_r_mib: tuple[int, int, int]
    dflash2_auto_gate: str
    estimate_source: str


BATTLEMAGE_SKU_CATALOG: dict[str, BattlemageSkuSpec] = {
    "bmg_g31_b70": BattlemageSkuSpec(
        sku_key="bmg_g31_b70",
        plan_profile="b70_32g",
        name="Intel Arc Pro B70",
        arch_target="bmg_g31",
        device_id="0xe223",
        device_id_candidates=("0xe223",),
        xe_core_count=32,
        max_clock_mhz=2800,
        nominal_vram_mib=32768,
        pin_bw_gbs=608,
        tbp_ref_w=230,
        pcie_max_gen=5,
        pcie_max_width=16,
        is_pro=True,
        pci_id_verified=True,
        vram_reserve_y_o_r_mib=(1536, 1024, 512),
        dflash2_auto_gate="on",
        estimate_source="measured",
    ),
    "bmg_g31_b65_super": BattlemageSkuSpec(
        sku_key="bmg_g31_b65_super",
        plan_profile="b65_super_32g",
        name="Intel Arc Pro B65 Super",
        arch_target="bmg_g31",
        device_id=None,  # Unverified until live lspci -d 8086: -nnvv capture lands
        device_id_candidates=("0xe222", "0xe220", "0xe221"),
        xe_core_count=20,
        max_clock_mhz=2750,
        nominal_vram_mib=32768,
        pin_bw_gbs=608,
        tbp_ref_w=260,
        pcie_max_gen=5,
        pcie_max_width=16,
        is_pro=True,
        pci_id_verified=False,
        vram_reserve_y_o_r_mib=(1536, 1024, 512),
        dflash2_auto_gate="on",
        estimate_source="heuristic",
    ),
    "bmg_g31_b65": BattlemageSkuSpec(
        sku_key="bmg_g31_b65",
        plan_profile="b65_32g",
        name="Intel Arc Pro B65",
        arch_target="bmg_g31",
        device_id="0xe222",
        device_id_candidates=("0xe222",),
        xe_core_count=20,
        max_clock_mhz=2400,
        nominal_vram_mib=32768,
        pin_bw_gbs=608,
        tbp_ref_w=200,
        pcie_max_gen=5,
        pcie_max_width=16,
        is_pro=True,
        pci_id_verified=True,
        vram_reserve_y_o_r_mib=(1536, 1024, 512),
        dflash2_auto_gate="on",
        estimate_source="heuristic",
    ),
    "bmg_g21_b60": BattlemageSkuSpec(
        sku_key="bmg_g21_b60",
        plan_profile="b60_24g",
        name="Intel Arc Pro B60",
        arch_target="bmg_g21",
        device_id="0xe211",
        device_id_candidates=("0xe211",),
        xe_core_count=20,
        max_clock_mhz=2400,
        nominal_vram_mib=24576,
        pin_bw_gbs=456,
        tbp_ref_w=200,
        pcie_max_gen=5,
        pcie_max_width=8,
        is_pro=True,
        pci_id_verified=True,
        vram_reserve_y_o_r_mib=(1536, 1024, 512),
        dflash2_auto_gate="on_check_pcie",
        estimate_source="heuristic",
    ),
    "bmg_g21_b50": BattlemageSkuSpec(
        sku_key="bmg_g21_b50",
        plan_profile="b50_16g",
        name="Intel Arc Pro B50",
        arch_target="bmg_g21",
        device_id="0xe212",
        device_id_candidates=("0xe212",),
        xe_core_count=16,
        max_clock_mhz=2600,
        nominal_vram_mib=16384,
        pin_bw_gbs=224,
        tbp_ref_w=70,
        pcie_max_gen=5,
        pcie_max_width=8,
        is_pro=True,
        pci_id_verified=True,
        vram_reserve_y_o_r_mib=(640, 384, 192),
        dflash2_auto_gate="off",
        estimate_source="heuristic",
    ),
    "bmg_g21_b580": BattlemageSkuSpec(
        sku_key="bmg_g21_b580",
        plan_profile="b580_12g",
        name="Intel Arc B580",
        arch_target="bmg_g21",
        device_id="0xe20b",
        device_id_candidates=("0xe20b",),
        xe_core_count=20,
        max_clock_mhz=2670,
        nominal_vram_mib=12288,
        pin_bw_gbs=456,
        tbp_ref_w=190,
        pcie_max_gen=4,
        pcie_max_width=8,
        is_pro=False,
        pci_id_verified=True,
        vram_reserve_y_o_r_mib=(640, 384, 192),
        dflash2_auto_gate="off",
        estimate_source="heuristic",
    ),
    "bmg_g21_b570": BattlemageSkuSpec(
        sku_key="bmg_g21_b570",
        plan_profile="b570_10g",
        name="Intel Arc B570",
        arch_target="bmg_g21",
        device_id="0xe20c",
        device_id_candidates=("0xe20c",),
        xe_core_count=18,
        max_clock_mhz=2500,
        nominal_vram_mib=10240,
        pin_bw_gbs=380,
        tbp_ref_w=150,
        pcie_max_gen=4,
        pcie_max_width=8,
        is_pro=False,
        pci_id_verified=True,
        vram_reserve_y_o_r_mib=(640, 384, 192),
        dflash2_auto_gate="off",
        estimate_source="heuristic",
    ),
}

_DIRECT_DEVICE_ID_TO_SKU: dict[str, str] = {
    "0xe223": "bmg_g31_b70",
    "0xe211": "bmg_g21_b60",
    "0xe212": "bmg_g21_b50",
    "0xe20b": "bmg_g21_b580",
    "0xe20c": "bmg_g21_b570",
}


@dataclass(frozen=True)
class SkuIdentificationResult:
    sku_key: str
    plan_profile: str | None
    name: str
    vendor_id: str | None
    device_id: str | None
    subsystem_id: str | None
    arch_target: str | None
    xe_core_count: int | None
    is_pro: bool | None
    pci_id_verified: bool
    disambiguated_by: tuple[str, ...]
    estimate_source: str
    nominal_vram_mib: int | None
    pin_bw_gbs: int | None
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["findings"] = [f.to_dict() for f in self.findings]
        return data


def identify_battlemage_sku(
    vendor_id: str,
    device_id: str,
    *,
    xe_core_count: int | None = None,
    subsystem_id: str | None = None,
    max_boost_mhz: int | None = None,
    power_limit_default_w: int | None = None,
    sustained_clock_mhz: int | None = None,
    card_count: int = 1,
    gpu_bdf: str | None = None,
    known_b65_super_ssids: Collection[str] | None = None,
) -> SkuIdentificationResult:
    """Identify Intel Battlemage GPU SKU with B65 vs B65 Super collision disambiguation.

    Never hard-matches Arc Pro B65 Super on device_id alone: 0xE222 (and candidate
    BMG-G31 IDs 0xE220/0xE221) may collide with base Arc Pro B65. Disambiguates using:
      1. Confirmed AIB subsystem ID allowlist (currently empty pending live dumps),
      2. max_boost_mhz >= 2650, or
      3. power_limit_default_w >= 230.
    """
    norm_vendor = normalize_pci_hex(vendor_id)
    norm_device = normalize_pci_hex(device_id)
    norm_ssid = normalize_subsystem_id(subsystem_id)
    findings: list[Finding] = []

    if norm_vendor != INTEL_VENDOR_ID or norm_device is None:
        findings.append(
            Finding(
                code="UNKNOWN_VENDOR_OR_DEVICE",
                severity="warn",
                component="sku_probe",
                gpu_bdf=gpu_bdf,
                message=f"Unrecognized PCI ID {vendor_id!r}:{device_id!r} (expected Intel 0x8086 Battlemage).",
                remediation="Verify lspci -d 8086: -nnvv output before assigning a hardware tier.",
            )
        )
        return SkuIdentificationResult(
            sku_key="unknown",
            plan_profile=None,
            name="Unknown GPU",
            vendor_id=norm_vendor,
            device_id=norm_device,
            subsystem_id=norm_ssid,
            arch_target=None,
            xe_core_count=xe_core_count,
            is_pro=None,
            pci_id_verified=False,
            disambiguated_by=(),
            estimate_source="heuristic",
            nominal_vram_mib=None,
            pin_bw_gbs=None,
            findings=tuple(findings),
        )

    # Collision zone: 0xE222 (verified base B65) plus candidate BMG-G31 IDs 0xE220/0xE221.
    if norm_device in B65_SUPER_CANDIDATE_DEVICE_IDS:
        allowlist = (
            B65_SUPER_KNOWN_SSIDS
            if known_b65_super_ssids is None
            else frozenset(
                s for raw in known_b65_super_ssids if (s := normalize_subsystem_id(raw)) is not None
            )
        )

        # Spec Section 1.3: xe_core_count MUST read 20; if 32, flag UNKNOWN_G31_SKU.
        if xe_core_count == 32 or (xe_core_count is not None and xe_core_count != 20):
            findings.append(
                Finding(
                    code="UNKNOWN_G31_SKU",
                    severity="warn",
                    component="sku_probe",
                    gpu_bdf=gpu_bdf,
                    message=(
                        f"Device {norm_vendor}:{norm_device} reported xe_core_count={xe_core_count} "
                        "(expected 20 for Arc Pro B65 / B65 Super); refusing to label as B65 Super."
                    ),
                    remediation="Capture lspci -d 8086: -nnvv and zeinfo/xpu-smi discovery -j to confirm SKU.",
                )
            )
            return SkuIdentificationResult(
                sku_key="unknown_g31",
                plan_profile=None,
                name=f"Unknown Intel BMG-G31 ({norm_device}, {xe_core_count} Xe)",
                vendor_id=norm_vendor,
                device_id=norm_device,
                subsystem_id=norm_ssid,
                arch_target="bmg_g31",
                xe_core_count=xe_core_count,
                is_pro=None,
                pci_id_verified=False,
                disambiguated_by=(),
                estimate_source="heuristic",
                nominal_vram_mib=None,
                pin_bw_gbs=None,
                findings=tuple(findings),
            )

        if xe_core_count is None:
            findings.append(
                Finding(
                    code="XE_CORE_COUNT_UNAVAILABLE",
                    severity="warn",
                    component="sku_probe",
                    gpu_bdf=gpu_bdf,
                    message=(
                        f"Device {norm_vendor}:{norm_device} has no xe_core_count telemetry; "
                        "cannot safely confirm Arc Pro B65 Super vs base B65."
                    ),
                    remediation="Provide xe_core_count from Level Zero / xpu-smi before classifying as B65 Super.",
                )
            )
            return SkuIdentificationResult(
                sku_key="bmg_g31_b65_unverified",
                plan_profile="b65_32g",
                name="Intel Arc Pro B65 (unverified bin)",
                vendor_id=norm_vendor,
                device_id=norm_device,
                subsystem_id=norm_ssid,
                arch_target="bmg_g31",
                xe_core_count=None,
                is_pro=True,
                pci_id_verified=False,
                disambiguated_by=(),
                estimate_source="heuristic",
                nominal_vram_mib=32768,
                pin_bw_gbs=608,
                findings=tuple(findings),
            )

        # xe_core_count == 20: evaluate B65 Super disambiguation signals.
        signals: list[str] = []
        ssid_matched = norm_ssid is not None and norm_ssid in allowlist
        if ssid_matched:
            signals.append("subsystem_id_allowlist")
        if max_boost_mhz is not None and max_boost_mhz >= B65_SUPER_MIN_BOOST_MHZ:
            signals.append(f"max_boost_mhz>={B65_SUPER_MIN_BOOST_MHZ}")
        if power_limit_default_w is not None and power_limit_default_w >= B65_SUPER_MIN_POWER_LIMIT_W:
            signals.append(f"power_limit_default_w>={B65_SUPER_MIN_POWER_LIMIT_W}")

        if signals:
            spec = BATTLEMAGE_SKU_CATALOG["bmg_g31_b65_super"]
            findings.append(
                Finding(
                    code="B65_SUPER_PCI_ID_UNVERIFIED",
                    severity="info",
                    component="sku_probe",
                    gpu_bdf=gpu_bdf,
                    message=(
                        f"Arc Pro B65 Super PCI device ID ({norm_device}) is [UNVERIFIED] "
                        "and may collide with base Arc Pro B65 (0xe222)."
                    ),
                    remediation="Capture live lspci -d 8086: -nnvv and AIB subsystem ID via b70 contrib-kit.",
                )
            )
            if not ssid_matched:
                findings.append(
                    Finding(
                        code="SKU_DISAMBIGUATED_BY_POWER_CLOCK",
                        severity="info",
                        component="sku_probe",
                        gpu_bdf=gpu_bdf,
                        message=(
                            f"Disambiguated {norm_device} as Arc Pro B65 Super via {', '.join(signals)} "
                            "(subsystem_id not yet in verified allowlist)."
                        ),
                        remediation="Record subsystem_id in B65_SUPER_KNOWN_SSIDS after retail silicon confirmation.",
                    )
                )
            if norm_device in {"0xe220", "0xe221"}:
                findings.append(
                    Finding(
                        code="B65_SUPER_CANDIDATE_G31_ID",
                        severity="info",
                        component="sku_probe",
                        gpu_bdf=gpu_bdf,
                        message=f"Matched alternate candidate BMG-G31 device ID {norm_device} (not 0xe222).",
                        remediation="Confirm exact retail PCI ID against pci.ids and Intel ARK.",
                    )
                )
            if card_count >= 2 and power_limit_default_w is not None and power_limit_default_w >= B65_SUPER_RACK_POWER_WARN_W:
                total_w = card_count * power_limit_default_w
                b70_ref_w = card_count * BATTLEMAGE_SKU_CATALOG["bmg_g31_b70"].tbp_ref_w
                findings.append(
                    Finding(
                        code="B65_SUPER_TBP_THERMAL_CHECK",
                        severity="warn",
                        component="sku_probe",
                        gpu_bdf=gpu_bdf,
                        message=(
                            f"{card_count}x Arc Pro B65 Super draws ~{total_w} W GPU-only "
                            f"at {power_limit_default_w} W/card (vs ~{b70_ref_w} W for {card_count}x B70 ref)."
                        ),
                        remediation="Verify PSU headroom, PCIe power cables, and chassis airflow before sustained load.",
                    )
                )
            if sustained_clock_mhz is not None and sustained_clock_mhz < B65_SUPER_THROTTLE_WARN_MHZ:
                findings.append(
                    Finding(
                        code="B65_SUPER_CLOCK_THROTTLE",
                        severity="warn",
                        component="sku_probe",
                        gpu_bdf=gpu_bdf,
                        message=(
                            f"Sustained load clock {sustained_clock_mhz} MHz fell below "
                            f"{B65_SUPER_THROTTLE_WARN_MHZ} MHz (>10.9% under 2750 MHz ceiling)."
                        ),
                        remediation="Check blower thermals (>80 C) and board power cap; card is performing near base B65.",
                    )
                )
            findings.append(
                Finding(
                    code="SKU_NO_SILICON_RECEIPT",
                    severity="info",
                    component="sku_probe",
                    gpu_bdf=gpu_bdf,
                    message="Arc Pro B65 Super has no verified native silicon receipt yet (estimate_source='heuristic').",
                    remediation="Run b70 contrib-kit on physical hardware before promoting estimates to measured.",
                )
            )
            return SkuIdentificationResult(
                sku_key=spec.sku_key,
                plan_profile=spec.plan_profile,
                name=spec.name,
                vendor_id=norm_vendor,
                device_id=norm_device,
                subsystem_id=norm_ssid,
                arch_target=spec.arch_target,
                xe_core_count=xe_core_count,
                is_pro=spec.is_pro,
                pci_id_verified=False,
                disambiguated_by=tuple(signals),
                estimate_source=spec.estimate_source,
                nominal_vram_mib=spec.nominal_vram_mib,
                pin_bw_gbs=spec.pin_bw_gbs,
                findings=tuple(findings),
            )

        # No Super signal fired on 20-Xe G31 card.
        if norm_device == "0xe222":
            spec = BATTLEMAGE_SKU_CATALOG["bmg_g31_b65"]
            findings.append(
                Finding(
                    code="SKU_NO_SILICON_RECEIPT",
                    severity="info",
                    component="sku_probe",
                    gpu_bdf=gpu_bdf,
                    message="Arc Pro B65 has no verified native silicon receipt yet (estimate_source='heuristic').",
                    remediation="Run b70 contrib-kit on physical hardware before promoting estimates to measured.",
                )
            )
            return SkuIdentificationResult(
                sku_key=spec.sku_key,
                plan_profile=spec.plan_profile,
                name=spec.name,
                vendor_id=norm_vendor,
                device_id=norm_device,
                subsystem_id=norm_ssid,
                arch_target=spec.arch_target,
                xe_core_count=xe_core_count,
                is_pro=spec.is_pro,
                pci_id_verified=True,
                disambiguated_by=("device_id:0xe222",),
                estimate_source=spec.estimate_source,
                nominal_vram_mib=spec.nominal_vram_mib,
                pin_bw_gbs=spec.pin_bw_gbs,
                findings=tuple(findings),
            )

        # Alternate candidate ID (0xe220 / 0xe221) with 20 Xe cores and no Super clock/power signal.
        findings.append(
            Finding(
                code="UNKNOWN_G31_CANDIDATE_ID",
                severity="warn",
                component="sku_probe",
                gpu_bdf=gpu_bdf,
                message=(
                    f"Alternate BMG-G31 ID {norm_device} with 20 Xe cores did not meet "
                    "B65 Super clock (>=2650 MHz) or power (>=230 W) thresholds."
                ),
                remediation="Verify live SKU identity via lspci -d 8086: -nnvv and hwmon telemetry.",
            )
        )
        findings.append(
            Finding(
                code="SKU_NO_SILICON_RECEIPT",
                severity="info",
                component="sku_probe",
                gpu_bdf=gpu_bdf,
                message="Unverified B65 bin uses heuristic estimates only.",
                remediation="Run b70 contrib-kit to capture live hardware receipts.",
            )
        )
        return SkuIdentificationResult(
            sku_key="bmg_g31_b65_unverified",
            plan_profile="b65_32g",
            name="Intel Arc Pro B65 (unverified bin)",
            vendor_id=norm_vendor,
            device_id=norm_device,
            subsystem_id=norm_ssid,
            arch_target="bmg_g31",
            xe_core_count=xe_core_count,
            is_pro=True,
            pci_id_verified=False,
            disambiguated_by=(),
            estimate_source="heuristic",
            nominal_vram_mib=32768,
            pin_bw_gbs=608,
            findings=tuple(findings),
        )

    # Direct, non-colliding Battlemage SKUs (B70, B60, B50, B580, B570).
    sku_key = _DIRECT_DEVICE_ID_TO_SKU.get(norm_device)
    if sku_key is not None:
        spec = BATTLEMAGE_SKU_CATALOG[sku_key]
        if xe_core_count is not None and xe_core_count != spec.xe_core_count:
            findings.append(
                Finding(
                    code="XE_CORE_COUNT_MISMATCH",
                    severity="warn",
                    component="sku_probe",
                    gpu_bdf=gpu_bdf,
                    message=(
                        f"{spec.name} ({norm_device}) reported xe_core_count={xe_core_count}, "
                        f"expected {spec.xe_core_count}."
                    ),
                    remediation="Confirm driver telemetry and PCI device ID against Intel ARK.",
                )
            )
        if spec.estimate_source == "heuristic":
            findings.append(
                Finding(
                    code="SKU_NO_SILICON_RECEIPT",
                    severity="info",
                    component="sku_probe",
                    gpu_bdf=gpu_bdf,
                    message=f"{spec.name} has no verified native silicon receipt yet (estimate_source='heuristic').",
                    remediation="Run b70 contrib-kit on physical hardware before promoting estimates to measured.",
                )
            )
        return SkuIdentificationResult(
            sku_key=spec.sku_key,
            plan_profile=spec.plan_profile,
            name=spec.name,
            vendor_id=norm_vendor,
            device_id=norm_device,
            subsystem_id=norm_ssid,
            arch_target=spec.arch_target,
            xe_core_count=xe_core_count if xe_core_count is not None else spec.xe_core_count,
            is_pro=spec.is_pro,
            pci_id_verified=spec.pci_id_verified,
            disambiguated_by=(f"device_id:{norm_device}",),
            estimate_source=spec.estimate_source,
            nominal_vram_mib=spec.nominal_vram_mib,
            pin_bw_gbs=spec.pin_bw_gbs,
            findings=tuple(findings),
        )

    findings.append(
        Finding(
            code="UNKNOWN_INTEL_DEVICE_ID",
            severity="warn",
            component="sku_probe",
            gpu_bdf=gpu_bdf,
            message=f"Intel PCI device ID {norm_device} is not in the Battlemage SKU table.",
            remediation="Update BATTLEMAGE_SKU_CATALOG after verifying device on Intel ARK / pci.ids.",
        )
    )
    return SkuIdentificationResult(
        sku_key="unknown_intel",
        plan_profile=None,
        name=f"Unknown Intel GPU ({norm_device})",
        vendor_id=norm_vendor,
        device_id=norm_device,
        subsystem_id=norm_ssid,
        arch_target=None,
        xe_core_count=xe_core_count,
        is_pro=None,
        pci_id_verified=False,
        disambiguated_by=(),
        estimate_source="heuristic",
        nominal_vram_mib=None,
        pin_bw_gbs=None,
        findings=tuple(findings),
    )


def compute_b65_super_heuristics(card_count: int = 1) -> dict[str, Any]:
    """Compute grounded B65 Super vs B70 heuristic ratios (Section 1.2 & 1.5)."""
    if card_count < 1:
        raise ValueError("card_count must be >= 1")
    b70 = BATTLEMAGE_SKU_CATALOG["bmg_g31_b70"]
    b65s = BATTLEMAGE_SKU_CATALOG["bmg_g31_b65_super"]
    compute_scale = (b65s.xe_core_count * b65s.max_clock_mhz) / (b70.xe_core_count * b70.max_clock_mhz)
    bw_scale = b65s.pin_bw_gbs / b70.pin_bw_gbs
    return {
        "estimate_source": "heuristic",
        "compute_scale_vs_b70": round(compute_scale, 4),
        "prefill_range_vs_b70": (0.58, 0.68),
        "bw_scale_vs_b70": round(bw_scale, 4),
        "decode_range_vs_b70": (0.88, 0.98),
        "card_count": card_count,
        "b65_super_tbp_total_w": b65s.tbp_ref_w * card_count,
        "b70_ref_tbp_total_w": b70.tbp_ref_w * card_count,
        "tbp_delta_w": (b65s.tbp_ref_w - b70.tbp_ref_w) * card_count,
    }


# ---------------------------------------------------------------------------
# (b) ze_loader.dll / libze_loader.so Collision & Win11 Driver Checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoaderCandidate:
    path: str
    version: str | None = None
    source: str = "other"  # "bundled" | "system32" | "openvino" | "path" | "ld_library_path" | "other"
    is_active_resolved: bool = False
    bundled_pinned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_stale_ze_loader_version(version: str | None) -> bool:
    """Return True if version is parseable and <= 1.32.x (Windows Update v1.2.3 class)."""
    vt = parse_version_tuple(version)
    if vt is None:
        return False
    return vt[:2] <= ZE_LOADER_STALE_MAX_MAJOR_MINOR


def _is_openvino_path(path_str: str) -> bool:
    return "openvino" in path_str.lower()


def _is_system32_path(path_str: str) -> bool:
    norm = path_str.replace("/", "\\").lower()
    return "\\windows\\system32\\" in norm or norm.endswith("\\system32\\ze_loader.dll")


def discover_loader_candidates_from_dirs(
    search_dirs: Sequence[str | os.PathLike[str]],
    *,
    os_name: str = "linux",
    bundled_dir: str | os.PathLike[str] | None = None,
    version_lookup: Callable[[Path], str | None] | None = None,
) -> list[LoaderCandidate]:
    """Scan directories (e.g. PATH / LD_LIBRARY_PATH / bundled bin) for Level Zero loaders."""
    os_norm = os_name.strip().lower()
    if os_norm not in ("windows", "linux"):
        raise ValueError(f"Unsupported os_name={os_name!r}; expected 'windows' or 'linux'")

    bundled_resolved = Path(bundled_dir).resolve() if bundled_dir is not None else None
    found: list[LoaderCandidate] = []
    seen_paths: set[str] = set()
    active_assigned = False

    for raw_dir in search_dirs:
        if not raw_dir:
            continue
        dpath = Path(raw_dir)
        if not dpath.is_dir():
            continue
        if os_norm == "windows":
            matches = [dpath / "ze_loader.dll"] if (dpath / "ze_loader.dll").exists() else []
        else:
            matches = sorted(
                p for p in dpath.iterdir()
                if p.name == "libze_loader.so" or p.name.startswith("libze_loader.so.")
            )
        for m in matches:
            key = str(m)
            if key in seen_paths:
                continue
            seen_paths.add(key)

            is_bundled = bundled_resolved is not None and dpath.resolve() == bundled_resolved
            if is_bundled:
                source = "bundled"
            elif _is_openvino_path(key):
                source = "openvino"
            elif os_norm == "windows" and _is_system32_path(key):
                source = "system32"
            else:
                source = "ld_library_path" if os_norm == "linux" else "path"

            ver: str | None = None
            if version_lookup is not None:
                ver = version_lookup(m)
            if ver is None and os_norm == "linux":
                vt = parse_version_tuple(m.name)
                if vt is not None:
                    ver = ".".join(str(x) for x in vt[:3])

            is_active = not active_assigned
            active_assigned = True
            found.append(
                LoaderCandidate(
                    path=key,
                    version=ver,
                    source=source,
                    is_active_resolved=is_active,
                    bundled_pinned=is_bundled,
                )
            )
    return found


def check_ze_loader_collisions(
    os_name: str,
    candidates: Sequence[LoaderCandidate],
    *,
    tracing_layer_enabled: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Audit Level Zero loader resolution for <=1.32 overwrites and OpenVINO #194267 collisions.

    Returns a dictionary compatible with arcane.doctor.v2.schema.json's `ze_loader_check`
    keys plus structured `status`, `findings`, `below_recommended_1_37_0`, and `l0_v2_env_safe`.
    """
    os_norm = os_name.strip().lower()
    if os_norm not in ("windows", "linux"):
        raise ValueError(f"Unsupported os_name={os_name!r}; expected 'windows' or 'linux'")

    findings: list[Finding] = []
    stale_system32_v123 = False
    openvino_conflict_194267 = False
    below_recommended = False

    active = next((c for c in candidates if c.is_active_resolved), None)
    if active is None and candidates:
        active = candidates[0]

    resolved_path = active.path if active else None
    resolved_ver = active.version if active else None
    bundled_pinned = bool(active and (active.bundled_pinned or active.source == "bundled"))

    if not candidates:
        findings.append(
            Finding(
                code="ZE_LOADER_MISSING",
                severity="critical",
                component="ze_loader",
                message=f"No {'ze_loader.dll' if os_norm == 'windows' else 'libze_loader.so'} found in search path.",
                remediation="Bundle and prepend Intel Level Zero loader >= 1.34.0 (recommended 1.37.0).",
            )
        )

    openvino_candidates = [
        c for c in candidates if c.source == "openvino" or _is_openvino_path(c.path)
    ]
    non_openvino_candidates = [c for c in candidates if c not in openvino_candidates]

    if openvino_candidates and (non_openvino_candidates or tracing_layer_enabled or (active in openvino_candidates)):
        openvino_conflict_194267 = True
        sev = "critical" if (tracing_layer_enabled or active in openvino_candidates) else "warn"
        ov_paths = ", ".join(c.path for c in openvino_candidates)
        findings.append(
            Finding(
                code="ZE_LOADER_OPENVINO_194267",
                severity=sev,
                component="ze_loader",
                message=(
                    f"OpenVINO 2026.5 bundled Level Zero loader collision detected ({ov_paths}); "
                    "known crash with ze_tracing_layer during device discovery (bug #194267)."
                ),
                remediation=(
                    "Isolate or remove OpenVINO's bundled ze_loader.dll/libze_loader.so from PATH/LD_LIBRARY_PATH "
                    "and pin Arcane's bundled Intel loader (v1.37.0+)."
                ),
            )
        )

    for c in candidates:
        vt = parse_version_tuple(c.version)
        is_stale = is_stale_ze_loader_version(c.version)
        is_sys32 = c.source == "system32" or (os_norm == "windows" and _is_system32_path(c.path))
        if is_stale:
            if is_sys32:
                stale_system32_v123 = True
            if c is active:
                findings.append(
                    Finding(
                        code="ZE_LOADER_STALE_ACTIVE",
                        severity="critical",
                        component="ze_loader",
                        message=(
                            f"Active Level Zero loader {c.path} is stale version {c.version} (<= 1.32); "
                            "Windows Update v1.2.3 overwrite causes 0xC0000005 / missing zeDeviceGetSubDevices."
                        ),
                        remediation="Prepend bundled Intel ze_loader.dll / libze_loader.so (>= 1.34, recommended 1.37.0).",
                    )
                )
            elif is_sys32:
                findings.append(
                    Finding(
                        code="ZE_LOADER_STALE_SYSTEM32_SHADOWED",
                        severity="warn",
                        component="ze_loader",
                        message=(
                            f"Stale System32 loader {c.path} ({c.version} <= 1.32) detected but shadowed "
                            f"by active loader {resolved_path}."
                        ),
                        remediation="Keep LOAD_LIBRARY_SEARCH_APPLICATION_DIR / bundled loader pinned ahead of System32.",
                    )
                )
            else:
                findings.append(
                    Finding(
                        code="ZE_LOADER_STALE_PRESENT",
                        severity="warn",
                        component="ze_loader",
                        message=f"Stale secondary Level Zero loader {c.path} ({c.version} <= 1.32) present on search path.",
                        remediation="Remove obsolete loader copies to prevent accidental DLL/SO search-order hijack.",
                    )
                )
        elif c is active and vt is not None and vt < ZE_LOADER_RECOMMENDED:
            below_recommended = True
            findings.append(
                Finding(
                    code="ZE_LOADER_BELOW_1_37_0_DLLMAIN_FIX",
                    severity="info",
                    component="ze_loader",
                    message=(
                        f"Active Level Zero loader {c.version} passes > 1.32 floor but predates v1.37.0 "
                        "(#544 DllMain tracer teardown fix & #481 Timing Checker)."
                    ),
                    remediation="Upgrade bundled loader to v1.37.0 after 50x teardown validation passes.",
                )
            )

    if active is not None and active.version is None:
        findings.append(
            Finding(
                code="ZE_LOADER_VERSION_UNKNOWN",
                severity="warn",
                component="ze_loader",
                message=f"Could not determine version of active loader {active.path}.",
                remediation="Inspect loader via zelLoaderGetVersions / GetFileVersionInfoW.",
            )
        )

    distinct_versions = {
        parse_version_tuple(c.version) for c in candidates if parse_version_tuple(c.version) is not None
    }
    if len(distinct_versions) > 1:
        ver_list = ", ".join(sorted(_format_ver(v) for v in distinct_versions))
        findings.append(
            Finding(
                code="ZE_LOADER_VERSION_COLLISION",
                severity="warn",
                component="ze_loader",
                message=f"Multiple conflicting Level Zero loader versions present ({ver_list}).",
                remediation="Ensure only a single pinned Intel loader version is reachable at runtime.",
            )
        )

    if active is not None and not bundled_pinned:
        findings.append(
            Finding(
                code="ZE_LOADER_NOT_BUNDLED_PINNED",
                severity="info",
                component="ze_loader",
                message=f"Active loader {active.path} is not marked as bundled-pinned.",
                remediation="Prefer app-local bundled Intel ze_loader.dll / libze_loader.so for deterministic teardown.",
            )
        )

    # Check Level Zero V2 adapter kill-switches (oneAPI 2026.2 startup crash guard).
    l0_v2_env_safe = True
    if env is not None:
        for var in ("SYCL_UR_USE_LEVEL_ZERO_V2", "UR_LOADER_USE_LEVEL_ZERO_V2"):
            val = env.get(var)
            if val is not None and val.strip() not in ("", "0", "false", "FALSE", "off", "OFF"):
                l0_v2_env_safe = False
                findings.append(
                    Finding(
                        code="UR_L0_V2_ENABLED_HAZARD",
                        severity="critical",
                        component="ze_loader",
                        message=f"{var}={val!r} enables Level Zero V2 adapter (known Strata#5914/#9366 crashes).",
                        remediation=f"Export {var}=0 explicitly.",
                    )
                )
            elif val is None:
                findings.append(
                    Finding(
                        code="UR_L0_V2_UNPINNED",
                        severity="info",
                        component="ze_loader",
                        message=f"{var} is unset; pin {var}=0 to guard against oneAPI 2026.2 L0 V2 defaults.",
                        remediation=f"Export {var}=0 in launcher environment.",
                    )
                )

    return {
        "resolved_path": resolved_path,
        "version": resolved_ver,
        "bundled_pinned": bundled_pinned,
        "stale_system32_v123": stale_system32_v123,
        "openvino_conflict_194267": openvino_conflict_194267,
        "below_recommended_1_37_0": below_recommended,
        "l0_v2_env_safe": l0_v2_env_safe,
        "status": _worst_severity_status(findings),
        "candidates": [c.to_dict() for c in candidates],
        "findings": [f.to_dict() for f in findings],
    }


def compute_file_sha512(file_path: str | os.PathLike[str]) -> str:
    """Compute lowercase 128-hex SHA-512 digest of a local file."""
    h = hashlib.sha512()
    with Path(file_path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_win11_driver_sha512(
    version: str,
    *,
    installer_sha512: str | None = None,
    driver_date: str | None = None,
    file_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """SHA-512 stub disambiguating Win11 32.0.101.9261 Dec 2 Beta vs Dec 10 WHQL.

    Uses the documented 8-hex-char prefixes (`002106c0` WHQL vs `6284674a` Beta).
    Full 128-hex reference hashes are intentionally NOT fabricated here.
    """
    vt = parse_version_tuple(version)
    digest = installer_sha512
    computed_from_file = False
    if digest is None and file_path is not None:
        digest = compute_file_sha512(file_path)
        computed_from_file = True

    result: dict[str, Any] = {
        "version": version,
        "hash_stub_mode": "prefix_only_8hex",
        "hash_stub_note": (
            "Prefix-only verifier stub (002106c0 WHQL vs 6284674a Dec 2 Beta); "
            "pin full 128-hex official Intel digests once verified from signed release metadata."
        ),
        "computed_from_file": computed_from_file,
        "installer_sha512_prefix": None,
        "whql_9261_verified": None,
        "beta_9261_collision_risk": False,
        "date_valid": None,
        "status": "ok",
        "reason": None,
    }

    if vt != WIN11_CONSUMER_FLOOR:
        result["reason"] = "Version is not 32.0.101.9261; Beta/WHQL same-string collision check not triggered."
        return result

    date_bad = False
    if driver_date is not None:
        if _ISO_DATE_RE.fullmatch(driver_date.strip()):
            result["date_valid"] = driver_date.strip() >= WIN11_9261_WHQL_MIN_DATE
            if not result["date_valid"]:
                date_bad = True
        else:
            result["date_valid"] = False
            date_bad = True

    if not isinstance(digest, str) or not _HEX128_RE.fullmatch(digest.strip()):
        result["whql_9261_verified"] = None
        result["beta_9261_collision_risk"] = True
        result["status"] = "fail" if date_bad else "warn"
        result["reason"] = (
            "Win11 32.0.101.9261 requires a valid 128-hex-char SHA-512 to disambiguate "
            "Dec 2 Beta (6284674a...) from Dec 10 WHQL (002106c0...)."
        )
        if date_bad:
            result["reason"] += f" Additionally driver_date={driver_date!r} precedes {WIN11_9261_WHQL_MIN_DATE}."
        return result

    digest_low = digest.strip().lower()
    result["installer_sha512_prefix"] = digest_low[:8]

    if digest_low.startswith(WIN11_9261_BETA_SHA512_PREFIX):
        result["whql_9261_verified"] = False
        result["beta_9261_collision_risk"] = True
        result["status"] = "fail"
        result["reason"] = (
            "Matched Dec 2, 2026 Beta 9261 SHA-512 prefix (6284674a...); "
            "Dec 10 WHQL (002106c0...) is required."
        )
        return result

    if digest_low.startswith(WIN11_9261_WHQL_SHA512_PREFIX):
        if date_bad:
            result["whql_9261_verified"] = False
            result["beta_9261_collision_risk"] = True
            result["status"] = "fail"
            result["reason"] = (
                f"SHA-512 prefix matches WHQL (002106c0...), but driver_date={driver_date!r} "
                f"is invalid or precedes {WIN11_9261_WHQL_MIN_DATE}."
            )
            return result
        result["whql_9261_verified"] = True
        result["beta_9261_collision_risk"] = False
        result["status"] = "ok"
        result["reason"] = "Matched Dec 10, 2026 WHQL 9261 SHA-512 prefix (002106c0...)."
        return result

    result["whql_9261_verified"] = False
    result["beta_9261_collision_risk"] = True
    result["status"] = "fail" if date_bad else "warn"
    result["reason"] = (
        f"Unrecognized Win11 9261 SHA-512 prefix ({digest_low[:12]}...); "
        "neither known WHQL (002106c0...) nor Dec 2 Beta (6284674a...)."
    )
    return result


def check_win11_driver(
    version: str,
    *,
    branch: str = "arc_pro",
    driver_date: str | None = None,
    installer_sha512: str | None = None,
    file_path: str | os.PathLike[str] | None = None,
    discrete_bmg_count: int = 1,
    has_enabled_igpu: bool = False,
    installed_versions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate Win11 Arc driver against 8629/8976/9261 rules and K3 batch-64 guard."""
    if branch not in ("arc_pro", "consumer", "mixed", "unknown"):
        raise ValueError(f"Invalid branch={branch!r}")

    findings: list[Finding] = []
    vt = parse_version_tuple(version)
    effective_branch = branch

    if installed_versions:
        parsed_all = [v for s in installed_versions if (v := parse_version_tuple(s)) is not None]
        has_pro = any(v == WIN11_PRO_FLOOR for v in parsed_all)
        has_consumer = any(v >= WIN11_CONSUMER_FLOOR or v in (WIN11_9150, WIN11_9175) for v in parsed_all)
        if has_pro and has_consumer:
            effective_branch = "mixed"

    if effective_branch == "mixed":
        findings.append(
            Finding(
                code="WIN11_MIXED_PRO_CONSUMER_BRANCH",
                severity="warn",
                component="win11_driver",
                message="Mixed Arc Pro (8976) and consumer Game-On (9261+) driver branches detected.",
                remediation="Align rig on a single driver branch; Pro 8976 can fail to enumerate B580 (Code 31).",
            )
        )

    multi_bmg_igpu_hazard = bool(discrete_bmg_count >= 2 and has_enabled_igpu)
    if multi_bmg_igpu_hazard:
        findings.append(
            Finding(
                code="WIN11_MULTI_BMG_IGPU_WDDM_HAZARD",
                severity="warn",
                component="win11_driver",
                message=(
                    f"{discrete_bmg_count} discrete Battlemage GPUs with enabled iGPU on Windows 11 "
                    "triggers WDDM degradation / rdpidd.dll adapter misattribution (Intel #138123)."
                ),
                remediation="Disable the integrated GPU in BIOS/UEFI when running 2+ discrete Arc GPUs on Win11.",
            )
        )

    floor = WIN11_PRO_FLOOR if effective_branch == "arc_pro" else WIN11_CONSUMER_FLOOR
    if vt is None:
        findings.append(
            Finding(
                code="WIN11_DRIVER_VERSION_INVALID",
                severity="critical",
                component="win11_driver",
                message=f"Could not parse Windows 11 driver version {version!r}.",
                remediation="Query Win32_VideoController DriverVersion via Get-CimInstance.",
            )
        )
        return {
            "version": version,
            "branch": effective_branch,
            "driver_date": driver_date,
            "floor_version": _format_ver(floor),
            "meets_floor": False,
            "bsod_0xd1_risk": True,
            "bsod_0xd1_persists_through_9261": True,
            "gen4_downgrade_hazard": False,
            "whql_9261_verified": None,
            "beta_9261_collision_risk": False,
            "multi_bmg_igpu_wddm_hazard": multi_bmg_igpu_hazard,
            "recommended_arc_batch": 64,
            "k3_batch64_mandatory": True,
            "sha512_check": None,
            "status": _worst_severity_status(findings),
            "findings": [f.to_dict() for f in findings],
        }

    meets_floor = vt >= floor
    gen4_downgrade_hazard = vt <= WIN11_8629
    bsod_0xd1_risk = vt < WIN11_PRO_FLOOR or vt == WIN11_8629
    sha_info: dict[str, Any] | None = None
    whql_9261_verified: bool | None = None
    beta_9261_collision_risk = False

    if vt < WIN11_8629:
        findings.append(
            Finding(
                code="WIN11_DRIVER_BELOW_8629",
                severity="critical",
                component="win11_driver",
                message=f"Win11 driver {version} is below minimum baseline 32.0.101.8629.",
                remediation="Upgrade to 32.0.101.8976+ (Arc Pro) or 32.0.101.9261 WHQL (consumer).",
            )
        )
    elif vt == WIN11_8629:
        findings.append(
            Finding(
                code="WIN11_DRIVER_8629_0XD1_AND_GEN4",
                severity="warn",
                component="win11_driver",
                message=(
                    "Win11 driver 32.0.101.8629 has known repeatable BSOD 0xD1 in igdkmdnd64.sys "
                    "(#137949) and irreversible PCIe Gen4 downgrade hazard."
                ),
                remediation="Upgrade to 32.0.101.8976+ (Pro) or 32.0.101.9261 WHQL and keep ARC_BATCH=64.",
            )
        )
    elif vt == WIN11_PRO_FLOOR:
        findings.append(
            Finding(
                code="WIN11_DRIVER_8976_PRO_BASELINE",
                severity="info",
                component="win11_driver",
                message="Win11 driver 32.0.101.8976 meets the Arc Pro Q3.26 WHQL floor.",
                remediation="Keep ARC_BATCH=64 enabled (K3 regular cmdlist batching remains mandatory).",
            )
        )
        if effective_branch == "consumer":
            findings.append(
                Finding(
                    code="WIN11_CONSUMER_BELOW_9261",
                    severity="warn",
                    component="win11_driver",
                    message="Consumer Arc branch is on 32.0.101.8976 (< 32.0.101.9261 WHQL floor).",
                    remediation="Upgrade consumer Arc GPUs to Dec 10, 2026 WHQL 32.0.101.9261 (SHA-512 002106c0...).",
                )
            )
    elif vt in (WIN11_9150, WIN11_9175):
        findings.append(
            Finding(
                code="WIN11_DRIVER_9150_9175_BEX64_WATCH",
                severity="warn",
                component="win11_driver",
                message=(
                    f"Win11 driver {version} exhibits elevated ze_intel_gpu64.dll BEX64 fastfail rate "
                    "(Strata#9366: 38 crashes/11.5h on 9175 vs 6/day on Pro 8976)."
                ),
                remediation="Move to Pro 32.0.101.8976 or Dec 10 WHQL 32.0.101.9261 (SHA-512 002106c0...).",
            )
        )
    elif vt == WIN11_CONSUMER_FLOOR:
        sha_info = verify_win11_driver_sha512(
            version,
            installer_sha512=installer_sha512,
            driver_date=driver_date,
            file_path=file_path,
        )
        whql_9261_verified = sha_info["whql_9261_verified"]
        beta_9261_collision_risk = sha_info["beta_9261_collision_risk"]
        if sha_info["status"] == "fail":
            findings.append(
                Finding(
                    code="WIN11_9261_BETA_OR_DATE_COLLISION",
                    severity="critical",
                    component="win11_driver",
                    message=sha_info["reason"],
                    remediation="Install genuine Dec 10, 2026 WHQL 32.0.101.9261 (SHA-512 prefix 002106c0...).",
                )
            )
        elif sha_info["status"] == "warn":
            findings.append(
                Finding(
                    code="WIN11_9261_SHA512_UNVERIFIED",
                    severity="warn",
                    component="win11_driver",
                    message=sha_info["reason"],
                    remediation="Verify installer SHA-512 against official Intel WHQL release metadata (002106c0...).",
                )
            )
    elif vt == WIN11_9263_BETA:
        findings.append(
            Finding(
                code="WIN11_9263_BETA_NON_WHQL",
                severity="warn",
                component="win11_driver",
                message="Win11 driver 32.0.101.9263 is a non-WHQL Beta Feature Driver (Dec 14, 2026).",
                remediation="Use WHQL 32.0.101.9261 (consumer) or 32.0.101.8976 (Arc Pro) for stable runs.",
            )
        )
    elif not meets_floor:
        findings.append(
            Finding(
                code="WIN11_DRIVER_BELOW_FLOOR",
                severity="warn",
                component="win11_driver",
                message=f"Win11 driver {version} is below branch floor {_format_ver(floor)}.",
                remediation=f"Upgrade to >= {_format_ver(floor)} WHQL.",
            )
        )

    # K3 regular cmdlist batching remains mandatory even through 32.0.101.9261 WHQL.
    findings.append(
        Finding(
            code="WIN11_0XD1_K3_BATCH64_MANDATORY",
            severity="info",
            component="win11_driver",
            message=(
                "DPC BSOD 0xD1 / LiveKernelEvent 141 persist through 32.0.101.9261; "
                "K3 regular command-list batching (ARC_BATCH=64) remains mandatory."
            ),
            remediation="Keep ARC_BATCH=64 enabled on all Windows 11 Battlemage runs.",
        )
    )

    return {
        "version": version,
        "branch": effective_branch,
        "driver_date": driver_date,
        "floor_version": _format_ver(floor),
        "meets_floor": meets_floor,
        "bsod_0xd1_risk": bsod_0xd1_risk,
        "bsod_0xd1_persists_through_9261": True,
        "gen4_downgrade_hazard": gen4_downgrade_hazard,
        "whql_9261_verified": whql_9261_verified,
        "beta_9261_collision_risk": beta_9261_collision_risk,
        "multi_bmg_igpu_wddm_hazard": multi_bmg_igpu_hazard,
        "recommended_arc_batch": 64,
        "k3_batch64_mandatory": True,
        "sha512_check": sha_info,
        "status": _worst_severity_status(findings),
        "findings": [f.to_dict() for f in findings],
    }


# ---------------------------------------------------------------------------
# (c) 50x Rapid Subprocess Start/Exit Teardown Stress Harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TeardownIterationResult:
    iteration: int
    returncode: int | None
    elapsed_ms: float
    ok: bool
    hung: bool
    crash_signal: str | None
    stderr_crash_match: str | None
    failure_reason: str | None
    stdout_preview: str
    stderr_preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TeardownStressReport:
    mode: str
    iterations_requested: int
    iterations_completed: int
    passed_count: int
    failed_count: int
    hang_count: int
    crash_signal_count: int
    unexpected_exit_count: int
    stderr_crash_count: int
    min_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float
    ok: bool
    results: tuple[TeardownIterationResult, ...] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["results"] = [r.to_dict() for r in self.results]
        return data


def classify_crash_exit_code(returncode: int) -> str | None:
    """Return a human-readable crash name if returncode indicates a POSIX signal or Win NTSTATUS crash."""
    unsigned = returncode & 0xFFFFFFFF
    if unsigned in WIN_CRASH_EXIT_CODES:
        return WIN_CRASH_EXIT_CODES[unsigned]
    if returncode < 0:
        sig_num = -returncode
        if sig_num in POSIX_CRASH_SIGNAL_NAMES:
            return POSIX_CRASH_SIGNAL_NAMES[sig_num]
        return f"SIGNAL_{sig_num}"
    return None


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _decode_preview(data: bytes | None, limit: int = 240) -> str:
    if not data:
        return ""
    return data.decode("utf-8", errors="replace").strip()[:limit]


def _run_with_ready_and_signal(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str] | None,
    cwd: str | os.PathLike[str] | None,
    timeout_s: float,
    grace_timeout_s: float,
    mode: str,
    ready_marker: bytes,
) -> tuple[int | None, bytes, bytes, bool]:
    """Start process, wait for ready_marker, send SIGTERM/SIGKILL, reap cleanly."""
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(env) if env is not None else None,
        cwd=str(cwd) if cwd is not None else None,
    )
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    ready_event = threading.Event()

    def _read_stdout() -> None:
        assert proc.stdout is not None
        buf = b""
        while True:
            chunk = proc.stdout.readline()
            if not chunk:
                break
            stdout_chunks.append(chunk)
            if not ready_event.is_set():
                buf += chunk
                if ready_marker in buf:
                    ready_event.set()

    def _read_stderr() -> None:
        assert proc.stderr is not None
        data = proc.stderr.read()
        if data:
            stderr_chunks.append(data)

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_out.start()
    t_err.start()

    hung = False
    if not ready_event.wait(timeout=timeout_s):
        hung = True
        proc.kill()
        try:
            proc.wait(timeout=grace_timeout_s)
        except subprocess.TimeoutExpired:
            pass
    else:
        if mode == "sigterm":
            proc.terminate()
        else:
            proc.kill()
        try:
            proc.wait(timeout=grace_timeout_s)
        except subprocess.TimeoutExpired:
            hung = True
            proc.kill()
            proc.wait(timeout=grace_timeout_s)

    t_out.join(timeout=1.0)
    t_err.join(timeout=1.0)
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    return proc.returncode, b"".join(stdout_chunks), b"".join(stderr_chunks), hung


def run_teardown_stress(
    cmd: Sequence[str],
    *,
    iterations: int = 50,
    timeout_s: float = 5.0,
    grace_timeout_s: float = 5.0,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    stdin_payload: bytes | None = None,
    mode: str = "normal",
    ready_marker: bytes | None = None,
    expected_exit_codes: Collection[int] = (0,),
    allow_sigterm_exit: bool = False,
    stderr_crash_patterns: Sequence[str] = DEFAULT_STDERR_CRASH_PATTERNS,
    stop_on_failure: bool = False,
) -> TeardownStressReport:
    """Run rapid subprocess start/exit teardown cycles (default 50x, <= 5 s hang threshold).

    Mirrors spec_b65_super_and_bline_parity_2027.md Checklist F (#544 DllMain teardown fix):
    catches hangs (>timeout_s), POSIX crash signals (SIGSEGV/SIGABRT/...), Windows NTSTATUS
    access-violation/heap-corruption codes (0xC0000005/0xC0000374/0xC0000409), unexpected
    exit codes, and crash signatures emitted on stderr.
    """
    if not cmd:
        raise ValueError("cmd must be a non-empty sequence")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if timeout_s <= 0 or grace_timeout_s <= 0:
        raise ValueError("timeout_s and grace_timeout_s must be > 0")
    if mode not in ("normal", "sigterm", "sigkill"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'normal', 'sigterm', or 'sigkill'")

    allowed_codes = set(expected_exit_codes)
    sigterm = getattr(signal, "SIGTERM", None)
    sigkill = getattr(signal, "SIGKILL", None)
    if mode == "sigterm" and allow_sigterm_exit and sigterm is not None:
        allowed_codes.add(-sigterm)
    if mode == "sigkill" and sigkill is not None:
        allowed_codes.add(-sigkill)

    results: list[TeardownIterationResult] = []
    timings_ms: list[float] = []
    hang_count = 0
    crash_signal_count = 0
    unexpected_exit_count = 0
    stderr_crash_count = 0

    for idx in range(iterations):
        t0 = time.monotonic()
        hung = False
        stdout_b = b""
        stderr_b = b""
        rc: int | None = None

        if mode in ("sigterm", "sigkill") and ready_marker is not None:
            rc, stdout_b, stderr_b, hung = _run_with_ready_and_signal(
                cmd,
                env=env,
                cwd=cwd,
                timeout_s=timeout_s,
                grace_timeout_s=grace_timeout_s,
                mode=mode,
                ready_marker=ready_marker,
            )
        else:
            proc = subprocess.Popen(
                list(cmd),
                stdin=subprocess.PIPE if stdin_payload is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=dict(env) if env is not None else None,
                cwd=str(cwd) if cwd is not None else None,
            )
            try:
                if mode == "normal":
                    stdout_b, stderr_b = proc.communicate(input=stdin_payload, timeout=timeout_s)
                elif mode == "sigterm":
                    proc.terminate()
                    stdout_b, stderr_b = proc.communicate(timeout=grace_timeout_s)
                else:
                    proc.kill()
                    stdout_b, stderr_b = proc.communicate(timeout=grace_timeout_s)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                hung = True
                proc.kill()
                try:
                    stdout_b, stderr_b = proc.communicate(timeout=grace_timeout_s)
                except subprocess.TimeoutExpired:
                    pass
                rc = proc.returncode

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        timings_ms.append(elapsed_ms)

        crash_sig: str | None = None
        if not hung and rc is not None:
            raw_sig = classify_crash_exit_code(rc)
            if raw_sig is not None:
                if not (
                    (mode == "sigkill" and sigkill is not None and rc == -sigkill)
                    or (mode == "sigterm" and allow_sigterm_exit and sigterm is not None and rc == -sigterm)
                ):
                    crash_sig = raw_sig

        stderr_text = stderr_b.decode("utf-8", errors="replace") if stderr_b else ""
        stderr_match = next((pat for pat in stderr_crash_patterns if pat in stderr_text), None)

        reasons: list[str] = []
        if hung:
            hang_count += 1
            reasons.append(f"hang>{timeout_s:.2f}s")
        if crash_sig is not None:
            crash_signal_count += 1
            reasons.append(f"crash:{crash_sig}")
        elif not hung and (rc is None or rc not in allowed_codes):
            unexpected_exit_count += 1
            reasons.append(f"exit_code={rc}")
        if stderr_match is not None:
            stderr_crash_count += 1
            reasons.append(f"stderr:{stderr_match}")

        iter_ok = len(reasons) == 0
        results.append(
            TeardownIterationResult(
                iteration=idx,
                returncode=rc,
                elapsed_ms=round(elapsed_ms, 3),
                ok=iter_ok,
                hung=hung,
                crash_signal=crash_sig,
                stderr_crash_match=stderr_match,
                failure_reason="; ".join(reasons) if reasons else None,
                stdout_preview=_decode_preview(stdout_b),
                stderr_preview=_decode_preview(stderr_b),
            )
        )
        if not iter_ok and stop_on_failure:
            break

    passed = sum(1 for r in results if r.ok)
    failed = len(results) - passed
    sorted_t = sorted(timings_ms)
    return TeardownStressReport(
        mode=mode,
        iterations_requested=iterations,
        iterations_completed=len(results),
        passed_count=passed,
        failed_count=failed,
        hang_count=hang_count,
        crash_signal_count=crash_signal_count,
        unexpected_exit_count=unexpected_exit_count,
        stderr_crash_count=stderr_crash_count,
        min_ms=round(sorted_t[0], 3) if sorted_t else 0.0,
        median_ms=round(statistics.median(sorted_t), 3) if sorted_t else 0.0,
        p95_ms=round(_percentile(sorted_t, 95.0), 3) if sorted_t else 0.0,
        max_ms=round(sorted_t[-1], 3) if sorted_t else 0.0,
        ok=(failed == 0 and hang_count == 0 and crash_signal_count == 0 and len(results) == iterations),
        results=tuple(results),
    )


# ---------------------------------------------------------------------------
# Optional JSON CLI entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Arc Pro B65 Super disambiguation, ze_loader collision, Win11 driver, and 50x teardown checks."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_id = sub.add_parser("identify", help="Identify an Intel Battlemage GPU SKU.")
    p_id.add_argument("--vendor", default="0x8086")
    p_id.add_argument("--device", required=True)
    p_id.add_argument("--xe-cores", type=int, default=None)
    p_id.add_argument("--ssid", default=None)
    p_id.add_argument("--max-boost-mhz", type=int, default=None)
    p_id.add_argument("--power-limit-w", type=int, default=None)
    p_id.add_argument("--sustained-clock-mhz", type=int, default=None)
    p_id.add_argument("--card-count", type=int, default=1)

    p_drv = sub.add_parser("check-win11", help="Check Windows 11 Arc driver version & SHA-512 stub.")
    p_drv.add_argument("--version", required=True)
    p_drv.add_argument("--branch", default="arc_pro", choices=("arc_pro", "consumer", "mixed", "unknown"))
    p_drv.add_argument("--driver-date", default=None)
    p_drv.add_argument("--sha512", default=None)
    p_drv.add_argument("--file", default=None)
    p_drv.add_argument("--discrete-bmg-count", type=int, default=1)
    p_drv.add_argument("--has-enabled-igpu", action="store_true")

    p_td = sub.add_parser("teardown", help="Run rapid subprocess teardown stress test.")
    p_td.add_argument("--iterations", type=int, default=50)
    p_td.add_argument("--timeout-s", type=float, default=5.0)
    p_td.add_argument("--mode", default="normal", choices=("normal", "sigterm", "sigkill"))
    p_td.add_argument("cmd", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.command == "identify":
        out = identify_battlemage_sku(
            args.vendor,
            args.device,
            xe_core_count=args.xe_cores,
            subsystem_id=args.ssid,
            max_boost_mhz=args.max_boost_mhz,
            power_limit_default_w=args.power_limit_w,
            sustained_clock_mhz=args.sustained_clock_mhz,
            card_count=args.card_count,
        ).to_dict()
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "check-win11":
        out = check_win11_driver(
            args.version,
            branch=args.branch,
            driver_date=args.driver_date,
            installer_sha512=args.sha512,
            file_path=args.file,
            discrete_bmg_count=args.discrete_bmg_count,
            has_enabled_igpu=args.has_enabled_igpu,
        )
        print(json.dumps(out, indent=2))
        return 1 if out["status"] == "fail" else 0

    if args.command == "teardown":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("teardown requires a target command after --")
        report = run_teardown_stress(
            cmd,
            iterations=args.iterations,
            timeout_s=args.timeout_s,
            mode=args.mode,
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.ok else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
