"""Doctor v2 structured diagnostics and Hardware Fit Checker (GET /v1/fit).

All probes here are read-only, strictly bounded in latency (<= 3s), and never
load GPU drivers or execute DLL code. Windows-specific OS probes are guarded on
`sys.platform == "win32"` unless explicitly injected via probe callbacks so
offline and cross-platform tests remain deterministic and fast.
"""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone, tzinfo
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 2

MIN_LINUX_NEO_VERSION = (26, 44)
WIN11_B70_KNOWN_GOOD_DRIVERS: tuple[str, ...] = (
    "32.0.101.8629",
    "32.0.101.8976",
    "32.0.101.9261",
)
WIN11_B70_MIN_DRIVER_TUPLE = (32, 0, 101, 8629)
WIN11_ZE_LOADER_EXPECTED_MIN = (1, 2, 3)
ZE_LOADER_STALE_MAX_MAJOR_MINOR = (1, 32)
ZE_LOADER_RECOMMENDED_MAJOR_MINOR = (1, 37)  # #481 Timing Checker & #544 DllMain fix
B65_SUPER_CANDIDATE_DEVICE_IDS: frozenset[str] = frozenset({"0xe222", "0xe220", "0xe221"})
B65_SUPER_MIN_BOOST_MHZ = 2650
B65_SUPER_MIN_POWER_LIMIT_W = 230
B65_SUPER_RACK_POWER_WARN_W = 250
B65_SUPER_THROTTLE_WARN_MHZ = 2450
# Intentionally empty until verified retail AIB subsystem dumps land.
B65_SUPER_KNOWN_SSIDS: frozenset[str] = frozenset()
WIN11_9261_WHQL_SHA512_PREFIX = "002106c0"
WIN11_9261_BETA_SHA512_PREFIX = "6284674a"
WIN11_9261_WHQL_MIN_DATE = "2026-12-08"
_HEX128_RE = re.compile(r"^[0-9a-fA-F]{128}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
REQUIRED_L0_EXPORTS: tuple[str, ...] = (
    "zeInit",
    "zeDriverGet",
    "zeDeviceGet",
    "zeContextCreate",
    "zeCommandQueueCreate",
    "zeMemAllocDevice",
)

# Exact Dell T2 Win11 WDDM commit rule.
DELL_T2_COMMIT_FORMULA = "ceil(1.011*(vram+vmm_reserved_va)+hpc_budget+1000)"
COMMIT_MULTIPLIER = 1.011
DEFAULT_HPC_BUDGET_MB = 1024
DEFAULT_FIXED_OVERHEAD_MB = 1000

_VALID_STATUSES = frozenset({"pass", "warn", "fail", "skip"})
_KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q8": 1.0625,
    "fp4": 0.5625,
    "q4_0": 0.5625,
    "q4": 0.5625,
}
_PLE_VRAM_GPU_FRACTION: dict[str, float] = {
    "host": 0.0,
    "partial": 0.5,
    "full": 1.0,
}
_PLE_VRAM_ALIASES: dict[str, str] = {
    "host": "host",
    "off": "host",
    "0": "host",
    "false": "host",
    "no": "host",
    "partial": "partial",
    "auto": "partial",
    "hybrid": "partial",
    "2": "partial",
    "full": "full",
    "on": "full",
    "1": "full",
    "true": "full",
    "yes": "full",
}
_WHEA_CACHE_TTL_S = 60.0
_whea_cache_lock = threading.Lock()
_whea_cache: tuple[float, dict[str, Any]] | None = None
_ASPM_CACHE_TTL_S = 60.0
_aspm_cache_lock = threading.Lock()
_aspm_cache: tuple[float, dict[str, Any]] | None = None
_DISPLAY_CLASS_REG_KEY = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_VER_RE = re.compile(r"^(?:[0-9]+:)?v?([0-9]+(?:\.[0-9]+){0,5})")
_ASPM_AC_RE = re.compile(r"Current\s+AC\s+Power\s+Setting\s+Index\s*:\s*(0x[0-9a-fA-F]+)", re.I)
_ASPM_MODE_NAMES = {0: "Off", 1: "Moderate power savings", 2: "Maximum power savings"}
_ASPM_REMEDIATION = "powercfg /setacvalueindex SCHEME_CURRENT SUB_PCIEXPRESS ASPM 0; powercfg /setactive SCHEME_CURRENT"
_WEVT_DATE_RE = re.compile(
    r"(?im)^\s*Date\s*:\s*([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?)\s*$"
)
_IGPU_NAME_RE = re.compile(
    r"\b(?:uhd|iris|integrated|lunar *lake|arrow *lake|meteor *lake|raptor *lake|alder *lake|xe-lpg)\b",
    re.I,
)
_BMG_KEYS = frozenset({"b70", "b60", "b50", "b580", "b570"})
_OPENCL_VENDORS_REG_KEY = r"SOFTWARE\Khronos\OpenCL\Vendors"
AMD_OPENCL_PAL_BUG_DRIVER = "3661.0"
AMD_OPENCL_PAL_CANARY_SUBGROUP_SIZE = 32
AMD_OPENCL_PAL_CANARY_EXPECTED_SUM = 528
AMD_OPENCL_PAL_CANARY_BROKEN_SUM = 136
_AMD_OPENCL_PAL_REMEDIATION = (
    "(a) Avoid cl_khr_subgroups (sub_group_reduce_add(1..32) returns 136 instead of 528) "
    "and use pure OpenCL 1.2 wave32 LDS reduction; "
    "(b) reuse/loan a single cl_command_queue per context to avoid the 10.5x 2-queue PAL cliff; "
    "(c) use lazy-grow scratch to avoid the ~64.8 MiB PAL fast-pool cliff under high VRAM pressure."
)


def _check(
    check_id: str,
    status: str,
    summary: str,
    remediation: str = "",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in _VALID_STATUSES:
        raise ValueError(f"Invalid doctor check status: {status!r}")
    return {
        "id": check_id,
        "status": status,
        "summary": summary,
        "remediation": remediation,
        "details": {} if details is None else dict(details),
    }


def parse_version_tuple(raw: str | None) -> tuple[int, ...] | None:
    """Parse numeric version components from package/driver strings (strips Debian epochs & suffixes)."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    m = _VER_RE.match(s)
    if not m:
        m = re.search(r"([0-9]+\.[0-9]+(?:\.[0-9]+){0,4})", s)
        if not m:
            return None
    parts = [int(p) for p in m.group(1).split(".")]
    return tuple(parts) if parts else None


def compute_win11_commit_budget_mb(
    vram_mb: float,
    vmm_reserved_va_mb: float = 0.0,
    hpc_budget_mb: float = DEFAULT_HPC_BUDGET_MB,
) -> int:
    """Exact Dell T2 Win11 WDDM commit rule: ceil(1.011*(vram+vmm_reserved_va)+hpc_budget+1000)."""
    return int(
        math.ceil(
            COMMIT_MULTIPLIER * (float(vram_mb) + float(vmm_reserved_va_mb))
            + float(hpc_budget_mb)
            + DEFAULT_FIXED_OVERHEAD_MB
        )
    )


def _pagefile_remediation_mb(
    required_commit_mb: int,
    phys_total_mb: int | None,
    deficit_mb: int,
    *,
    system_managed: bool | None = None,
) -> str:
    min_pf_mb = (
        max(deficit_mb + 4096, max(0, required_commit_mb - phys_total_mb) + 4096)
        if phys_total_mb is not None
        else deficit_mb + 4096
    )
    msg = (
        f"Increase the Windows NVMe pagefile in System Properties -> Advanced -> Performance -> "
        f"Virtual Memory to at least {min_pf_mb} MiB (~{math.ceil(min_pf_mb / 1024)} GiB initial/max) "
        f"so OS commit limit >= {required_commit_mb} MiB."
    )
    if system_managed is True:
        msg += (
            " Note: a Windows system-managed pagefile is enabled and auto-grows under load "
            "(up to available disk / OS cap), so runtime commit limit can expand beyond the current figure."
        )
    elif system_managed is None:
        msg += (
            " Note: Windows system-managed pagefiles auto-grow under load up to available disk / OS cap."
        )
    return msg


def read_commit_status_mb() -> dict[str, int | str | None] | None:
    """Read OS virtual-memory commit limit and availability in MiB without spawning subprocesses."""
    if sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        try:
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
        except (AttributeError, OSError):
            return None
        mib = 1024 * 1024
        return {
            "commit_limit_mb": int(status.ullTotalPageFile // mib),
            "commit_avail_mb": int(status.ullAvailPageFile // mib),
            "phys_total_mb": int(status.ullTotalPhys // mib),
            "phys_avail_mb": int(status.ullAvailPhys // mib),
            "pagefile_system_managed": _read_windows_pagefile_system_managed(),
            "source": "GlobalMemoryStatusEx",
        }
    try:
        vals: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if key in ("CommitLimit", "Committed_AS", "MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                parts = rest.split()
                if parts and parts[0].isdecimal():
                    vals[key] = int(parts[0])
        if not vals:
            return None
        phys_total = vals["MemTotal"] // 1024 if "MemTotal" in vals else None
        phys_avail = vals["MemAvailable"] // 1024 if "MemAvailable" in vals else None
        if "CommitLimit" in vals and "Committed_AS" in vals:
            limit_mb = vals["CommitLimit"] // 1024
            avail_mb = max(0, (vals["CommitLimit"] - vals["Committed_AS"]) // 1024)
            return {
                "commit_limit_mb": limit_mb,
                "commit_avail_mb": avail_mb,
                "phys_total_mb": phys_total,
                "phys_avail_mb": phys_avail,
                "source": "/proc/meminfo",
            }
        if phys_total is not None and phys_avail is not None:
            swap_total = vals.get("SwapTotal", 0) // 1024
            swap_free = vals.get("SwapFree", 0) // 1024
            return {
                "commit_limit_mb": phys_total + swap_total,
                "commit_avail_mb": phys_avail + swap_free,
                "phys_total_mb": phys_total,
                "phys_avail_mb": phys_avail,
                "source": "/proc/meminfo (ram+swap fallback)",
            }
    except (OSError, UnicodeError):
        return None
    return None


def _sha256_file(path: Path, max_bytes: int = 128 * 1024 * 1024) -> str | None:
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _win_file_version(path: Path) -> str | None:
    """Read PE FileVersion resource via version.dll without loading the target DLL."""
    if sys.platform != "win32" or not path.is_file():
        return None
    try:
        version_dll = ctypes.windll.version
        handle = ctypes.c_uint32(0)
        size = version_dll.GetFileVersionInfoSizeW(str(path), ctypes.byref(handle))
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            return None
        buf = ctypes.create_string_buffer(size)
        if not version_dll.GetFileVersionInfoW(str(path), 0, size, buf):
            return None
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint32(0)
        if not version_dll.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length)):
            return None
        if not isinstance(length.value, int) or length.value < 52 or not ptr.value:
            return None
        # VS_FIXEDFILEINFO: dwFileVersionMS at offset 8, dwFileVersionLS at offset 12
        fixed = ctypes.string_at(ptr.value, 20)
        if not isinstance(fixed, (bytes, bytearray)) or len(fixed) < 20:
            return None
        sig, _struc_ver, ms, ls = struct.unpack_from("<IIII", fixed, 0)
        if sig != 0xFEEF04BD:
            return None
        return f"{(ms >> 16) & 0xFFFF}.{ms & 0xFFFF}.{(ls >> 16) & 0xFFFF}.{ls & 0xFFFF}"
    except (AttributeError, OSError, struct.error, ValueError):
        return None


def parse_pe_exports(data: bytes) -> list[str] | None:
    """Pure-Python passive PE export-name table parser (never calls LoadLibrary)."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        return None
    (pe_off,) = struct.unpack_from("<I", data, 0x3C)
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\x00\x00":
        return None
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    if opt_off + opt_size > len(data) or opt_size < 96:
        return None
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x10B:  # PE32
        dd_off = opt_off + 96
    elif magic == 0x20B:  # PE32+
        dd_off = opt_off + 112
    else:
        return None
    if dd_off + 8 > opt_off + opt_size:
        return None
    exp_rva, exp_size = struct.unpack_from("<II", data, dd_off)
    if exp_rva == 0 or exp_size == 0:
        return []
    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        off = sec_off + i * 40
        if off + 40 > len(data):
            return None
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((vaddr, max(vsize, rsize), rptr, rsize))

    def rva_to_off(rva: int) -> int | None:
        for vaddr, span, rptr, rsize in sections:
            if vaddr <= rva < vaddr + span:
                delta = rva - vaddr
                if delta < rsize:
                    return rptr + delta
        return None

    exp_off = rva_to_off(exp_rva)
    if exp_off is None or exp_off + 40 > len(data):
        return None
    num_names = struct.unpack_from("<I", data, exp_off + 24)[0]
    names_rva = struct.unpack_from("<I", data, exp_off + 32)[0]
    names_off = rva_to_off(names_rva)
    if names_off is None or num_names > 65536 or names_off + num_names * 4 > len(data):
        return None
    exports: list[str] = []
    for i in range(num_names):
        (name_rva,) = struct.unpack_from("<I", data, names_off + i * 4)
        noff = rva_to_off(name_rva)
        if noff is None or noff >= len(data):
            continue
        end = data.find(b"\x00", noff, min(len(data), noff + 256))
        if end > noff:
            exports.append(data[noff:end].decode("ascii", errors="ignore"))
    return exports


def inspect_windows_dll(path: Path, *, compute_sha256: bool = True) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "version": None,
        "sha256": None,
        "exports": None,
    }
    if not info["exists"]:
        return info
    info["version"] = _win_file_version(path)
    if compute_sha256:
        info["sha256"] = _sha256_file(path)
    try:
        if path.stat().st_size <= 32 * 1024 * 1024:
            info["exports"] = parse_pe_exports(path.read_bytes())
    except OSError:
        pass
    return info


def _read_windows_intel_drivers() -> list[dict[str, Any]]:
    """Read Intel display adapter driver versions from the Windows registry (no subprocess)."""
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []
    drivers: list[dict[str, Any]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_REG_KEY) as root:
            idx = 0
            while idx < 64:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                except OSError:
                    break
                idx += 1
                if not sub_name.isdecimal():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        match_id = ""
                        try:
                            match_id = str(winreg.QueryValueEx(sub, "MatchingDeviceId")[0])
                        except OSError:
                            pass
                        if "ven_8086" not in match_id.lower():
                            continue
                        def _reg_str(name: str) -> str | None:
                            try:
                                val = winreg.QueryValueEx(sub, name)[0]
                                return str(val) if val is not None else None
                            except OSError:
                                return None
                        drivers.append({
                            "subkey": sub_name,
                            "matching_device_id": match_id,
                            "desc": _reg_str("DriverDesc") or "",
                            "version": _reg_str("DriverVersion"),
                            "date": _reg_str("DriverDate"),
                        })
                except OSError:
                    continue
    except OSError:
        return []
    return drivers


def _compact_dll_info(
    entry: dict[str, Any] | None,
    *,
    verbose: bool = False,
    include_required_lists: bool = True,
) -> dict[str, Any] | None:
    """Return DLL metadata with export summary fields, omitting the giant exports list unless verbose."""
    if not isinstance(entry, dict):
        return entry
    out = dict(entry)
    exps = out.get("exports")
    if isinstance(exps, list):
        exp_set = set(exps)
        out["export_count"] = len(exps)
        if include_required_lists:
            out["required_exports_present"] = [name for name in REQUIRED_L0_EXPORTS if name in exp_set]
            out["missing_required_exports"] = [name for name in REQUIRED_L0_EXPORTS if name not in exp_set]
        if not verbose:
            out.pop("exports", None)
    elif exps is None and "export_count" not in out:
        out["export_count"] = None
    return out


_WHEA_WINDOW_DAYS = 7
_WHEA_WINDOW_MS = _WHEA_WINDOW_DAYS * 86_400 * 1000
_WHEA_PROVIDERS_XPATH = "(Provider[@Name='Microsoft-Windows-WHEA-Logger'] or Provider[@Name='WHEA-Logger'])"


_WEVT_XML_TIME_RE = re.compile(r"<TimeCreated\b[^>]*\bSystemTime=['\"]([^'\"]+)['\"]", re.IGNORECASE)


def _parse_wevt_newest_timestamp(stdout: str, *, local_tz: tzinfo | None = None) -> str | None:
    """Extract the newest event ISO-8601 UTC timestamp from `wevtutil /rd:true` XML or text output."""
    if not isinstance(stdout, str) or not stdout:
        return None
    # Prefer `/f:xml` <TimeCreated SystemTime='...Z'/> (guaranteed true UTC on Windows;
    # `/f:text` notoriously prints local wall-clock time with a bogus trailing `Z`).
    m = _WEVT_XML_TIME_RE.search(stdout) or _WEVT_DATE_RE.search(stdout)
    if not m:
        return None
    raw = m.group(1).strip()
    try:
        # Trim 7-digit Windows FILETIME fractions to microseconds for datetime.fromisoformat
        # (including naive local timestamps with no trailing timezone suffix).
        norm = re.sub(r"(\.\d{6})\d+(?=(?:Z|[+-]|$))", r"\1", raw)
        norm = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", norm)
        dt = datetime.fromisoformat(norm.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=local_tz) if local_tz is not None else dt.astimezone()
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    except (ValueError, OSError, OverflowError):
        return raw


def _read_whea_17_events(
    *,
    timeout_s: float = 2.5,
    force_refresh: bool = False,
    window_days: int = _WHEA_WINDOW_DAYS,
    local_tz: tzinfo | None = None,
) -> dict[str, Any]:
    """Bounded read-only query of Windows Event Log WHEA-Logger Event ID 17 (<= 3s timeout)."""
    global _whea_cache
    if sys.platform != "win32":
        return {"skipped": True, "reason": "non-win32", "count": None, "window_days": window_days}
    now = time.monotonic()
    with _whea_cache_lock:
        if not force_refresh and local_tz is None and _whea_cache is not None and (now - _whea_cache[0]) < _WHEA_CACHE_TTL_S:
            return dict(_whea_cache[1])
    bounded = min(max(0.1, float(timeout_s)), 3.0)
    win_days = max(1, int(window_days))
    win_ms = win_days * 86_400 * 1000
    t_start = time.monotonic()
    capped_at = 20

    def _run_wevt(xpath: str, budget_s: float) -> tuple[int | None, str | None, str | None]:
        # Use /f:xml so TimeCreated/@SystemTime is genuine UTC (wevtutil /f:text prints local time with a literal Z).
        cmd = ["wevtutil", "qe", "System", f"/q:{xpath}", f"/c:{capped_at}", "/rd:true", "/f:xml"]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=max(0.1, budget_s),
            )
        except subprocess.TimeoutExpired:
            return None, None, f"wevtutil timed out after {budget_s:.1f}s"
        except PermissionError:
            return None, None, "access denied reading System event log"
        except (OSError, UnicodeError) as exc:
            return None, None, str(exc)
        stderr = proc.stderr if isinstance(proc.stderr, str) else ""
        stderr_l = stderr.lower()
        rc = proc.returncode
        if not isinstance(rc, int) or isinstance(rc, bool) or rc != 0:
            if "access is denied" in stderr_l or "0x5" in stderr_l or "privilege" in stderr_l:
                return None, None, "access denied reading WHEA-Logger events"
            return None, None, (stderr or f"wevtutil exited {rc}").strip()
        if not isinstance(proc.stdout, str):
            return None, None, "wevtutil stdout unavailable"
        stdout = proc.stdout
        xml_count = len(re.findall(r"<Event\b", stdout))
        count = xml_count if xml_count > 0 else len(re.findall(r"(?m)^\s*Event\[\d+\]:?", stdout))
        return count, _parse_wevt_newest_timestamp(stdout, local_tz=local_tz), None

    recent_xpath = f"*[System[{_WHEA_PROVIDERS_XPATH} and EventID=17 and TimeCreated[timediff(@SystemTime) <= {win_ms}]]]"
    recent_count, recent_newest, err = _run_wevt(recent_xpath, bounded)
    if err is not None or recent_count is None:
        return {"skipped": True, "reason": err or "unavailable", "count": None, "window_days": win_days}

    total_sample_count: int | None = recent_count
    all_newest: str | None = None
    rem_s = bounded - (time.monotonic() - t_start)
    if recent_count < capped_at and rem_s >= 0.25:
        all_xpath = f"*[System[{_WHEA_PROVIDERS_XPATH} and EventID=17]]"
        all_count, all_newest, all_err = _run_wevt(all_xpath, rem_s)
        if all_err is None and all_count is not None:
            total_sample_count = max(recent_count, all_count)

    newest_event_utc = recent_newest if recent_newest is not None else all_newest
    res: dict[str, Any] = {
        "skipped": False,
        "count": recent_count,
        "recent_count": recent_count,
        "total_sample_count": total_sample_count,
        "total_sample_capped_at": capped_at,
        "window_days": win_days,
        "capped_at": capped_at,
        "newest_event_utc": newest_event_utc,
        "providers": ["Microsoft-Windows-WHEA-Logger", "WHEA-Logger"],
    }
    with _whea_cache_lock:
        _whea_cache = (time.monotonic(), dict(res))
    return res


def _check_glibc_version(rep: Any, is_windows: bool) -> dict[str, Any]:
    if is_windows:
        return _check(
            "glibc_version",
            "skip",
            "glibc check skipped on Windows (not applicable; Windows does not use glibc).",
            "",
            {"platform": "windows", "version": getattr(rep, "glibc_version", "n/a"), "ok": None},
        )
    ver = str(getattr(rep, "glibc_version", "unknown") or "unknown")
    ok = bool(getattr(rep, "glibc_ok", False))
    return _check(
        "glibc_version",
        "pass" if ok else "fail",
        f"glibc {ver} meets >= 2.39." if ok else f"glibc {ver} is below required >= 2.39.",
        "" if ok else "Use Ubuntu 24.04+ (or a host with glibc >= 2.39) for prebuilt bmg_g31 releases.",
        {"platform": "posix", "version": ver, "ok": ok},
    )


def _check_neo_runtime(rep: Any, is_windows: bool, neo_probe: Callable[[], str | None] | None) -> dict[str, Any]:
    req_str = f"{MIN_LINUX_NEO_VERSION[0]}.{MIN_LINUX_NEO_VERSION[1]}"
    if is_windows and neo_probe is None:
        return _check(
            "neo_runtime_version",
            "skip",
            "Linux NEO compute runtime check skipped on Windows.",
            "",
            {"platform": "windows", "required_min": req_str, "detected": None},
        )
    raw = neo_probe() if neo_probe is not None else getattr(rep, "neo_version", None)
    parsed = parse_version_tuple(raw)
    if not raw or not parsed or len(parsed) < 2:
        return _check(
            "neo_runtime_version",
            "warn",
            f"Intel NEO compute runtime version unknown (requires >= {req_str}).",
            f"Install or upgrade libze-intel-gpu1 / intel-level-zero-gpu / intel-opencl-icd to >= {req_str}.",
            {"required_min": req_str, "detected": raw, "parsed": list(parsed) if parsed else None},
        )
    ok = (parsed[0], parsed[1]) >= MIN_LINUX_NEO_VERSION
    if ok:
        return _check(
            "neo_runtime_version",
            "pass",
            f"Intel NEO compute runtime {raw} meets >= {req_str}.",
            "",
            {"required_min": req_str, "detected": raw, "parsed": list(parsed)},
        )
    return _check(
        "neo_runtime_version",
        "fail",
        f"Intel NEO compute runtime {raw} is below required >= {req_str}.",
        f"Upgrade Intel NEO compute runtime (libze-intel-gpu1 / intel-opencl-icd) to >= {req_str}.",
        {"required_min": req_str, "detected": raw, "parsed": list(parsed)},
    )


def _check_win11_b70_driver(
    rep: Any,
    is_windows: bool,
    driver_probe: Callable[[], dict[str, Any] | list[dict[str, Any]] | None] | None,
    *,
    verbose: bool = False,
) -> dict[str, Any]:
    if not is_windows and driver_probe is None:
        return _check(
            "win11_b70_driver",
            "skip",
            "Windows 11 Arc Pro B70 driver allowlist check skipped on non-Windows OS.",
            "",
            {"allowlist": list(WIN11_B70_KNOWN_GOOD_DRIVERS)},
        )
    binaries: dict[str, dict[str, Any]] = {}
    drivers: list[dict[str, Any]] = []
    if driver_probe is not None:
        raw = driver_probe()
        if isinstance(raw, list):
            drivers = [dict(x) for x in raw if isinstance(x, dict)]
        elif isinstance(raw, dict):
            if "drivers" in raw and isinstance(raw["drivers"], list):
                drivers = [dict(x) for x in raw["drivers"] if isinstance(x, dict)]
            elif raw.get("version"):
                drivers = [dict(raw)]
            if isinstance(raw.get("binaries"), dict):
                binaries = dict(raw["binaries"])
    elif sys.platform == "win32":
        drivers = _read_windows_intel_drivers()
        sys32 = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32"
        candidates: list[tuple[str, Path]] = []
        ze_gpu = getattr(rep, "ze_intel_gpu", None)
        if ze_gpu:
            candidates.append(("ze_intel_gpu", Path(ze_gpu)))
        ze_loader = getattr(rep, "ze_loader", None)
        if ze_loader:
            candidates.append(("ze_loader", Path(ze_loader)))
        for dll_name in ("igc64.dll", "ze_intel_gpu64.dll", "ze_loader.dll"):
            p = sys32 / dll_name
            if p.is_file() and dll_name.removesuffix(".dll") not in binaries:
                candidates.append((dll_name, p))
        seen_paths: set[str] = set()
        for label, path in candidates:
            if label in binaries or not path.is_file():
                continue
            try:
                norm_p = str(path.resolve()).lower()
            except OSError:
                norm_p = str(path).lower()
            if norm_p in seen_paths:
                continue
            seen_paths.add(norm_p)
            binaries[label] = inspect_windows_dll(path, compute_sha256=True)

    b70_drivers = [
        d for d in drivers
        if "e223" in str(d.get("matching_device_id", "")).lower()
        or "b70" in str(d.get("desc", "")).lower()
    ]
    target = b70_drivers or drivers
    versions = [str(d.get("version")).strip() for d in target if d.get("version")]
    if not versions:
        status = "skip" if not getattr(rep, "b70_count", 0) or sys.platform != "win32" else "warn"
        if driver_probe is not None:
            status = "warn"
        return _check(
            "win11_b70_driver",
            status,
            "No Windows Intel Arc Pro B70 driver version could be read.",
            "Install WHQL driver 32.0.101.9261 (or 32.0.101.8976 / 32.0.101.8629) for Intel Arc Pro B70."
            if status == "warn" else "",
            {"allowlist": list(WIN11_B70_KNOWN_GOOD_DRIVERS), "drivers": target, "binaries": binaries},
        )

    broken = [d for d in target if d.get("broken") is True]
    bad_ver: list[str] = []
    unlisted: list[str] = []
    for ver in versions:
        if ver in WIN11_B70_KNOWN_GOOD_DRIVERS:
            continue
        parsed = parse_version_tuple(ver)
        if parsed and len(parsed) >= 4 and parsed[:4] < WIN11_B70_MIN_DRIVER_TUPLE:
            bad_ver.append(ver)
        else:
            unlisted.append(ver)

    compact_binaries = {
        label: _compact_dll_info(info, verbose=verbose, include_required_lists=False)
        for label, info in binaries.items()
    }
    details = {
        "allowlist": list(WIN11_B70_KNOWN_GOOD_DRIVERS),
        "versions": versions,
        "drivers": target,
        "binaries": compact_binaries,
    }
    if broken or bad_ver:
        flagged = sorted(set(bad_ver + [str(d.get("version") or "unknown") for d in broken]))
        return _check(
            "win11_b70_driver",
            "fail",
            f"Unsupported/stale Win11 B70 driver version(s): {', '.join(flagged)}.",
            "Install known-good WHQL Intel Arc Pro B70 driver 32.0.101.9261 (also validated: 32.0.101.8976, 32.0.101.8629).",
            details,
        )
    if unlisted:
        return _check(
            "win11_b70_driver",
            "warn",
            f"Win11 B70 driver version(s) {', '.join(sorted(set(unlisted)))} not in known-good allowlist.",
            "For validated stability, use WHQL driver 32.0.101.9261, 32.0.101.8976, or 32.0.101.8629.",
            details,
        )
    return _check(
        "win11_b70_driver",
        "pass",
        f"Win11 B70 driver {', '.join(sorted(set(versions)))} matches known-good WHQL allowlist.",
        "",
        details,
    )


def _normalize_pci_hex16(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
    if not cleaned or not re.fullmatch(r"[0-9a-f]{1,4}", cleaned):
        return None
    return f"0x{int(cleaned, 16):04x}"


def _normalize_ssid(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    parts = raw.strip().lower().replace("-", ":").split(":")
    if len(parts) != 2:
        return None
    sv = _normalize_pci_hex16(parts[0])
    sd = _normalize_pci_hex16(parts[1])
    if not sv or not sd:
        return None
    return f"{sv[2:]}:{sd[2:]}"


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
    known_b65_super_ssids: Any = None,
) -> dict[str, Any]:
    """Disambiguate Arc Pro B65 vs B65 Super without matching colliding IDs alone."""
    norm_v = _normalize_pci_hex16(vendor_id)
    norm_d = _normalize_pci_hex16(device_id)
    norm_ssid = _normalize_ssid(subsystem_id)
    codes: list[str] = []
    if norm_v != "0x8086" or norm_d is None:
        return {
            "sku_key": "unknown",
            "name": "Unknown GPU",
            "vendor_id": norm_v,
            "device_id": norm_d,
            "subsystem_id": norm_ssid,
            "pci_id_verified": False,
            "disambiguated_by": [],
            "estimate_source": "heuristic",
            "finding_codes": ["UNKNOWN_VENDOR_OR_DEVICE"],
        }
    direct = {
        "0xe223": ("bmg_g31_b70", "Intel Arc Pro B70", 32, True, "measured"),
        "0xe211": ("bmg_g21_b60", "Intel Arc Pro B60", 20, True, "heuristic"),
        "0xe212": ("bmg_g21_b50", "Intel Arc Pro B50", 16, True, "heuristic"),
        "0xe20b": ("bmg_g21_b580", "Intel Arc B580", 20, True, "heuristic"),
        "0xe20c": ("bmg_g21_b570", "Intel Arc B570", 18, True, "heuristic"),
    }
    if norm_d in direct:
        sku_key, name, exp_xe, verified, src = direct[norm_d]
        if xe_core_count is not None and xe_core_count != exp_xe:
            codes.append("XE_CORE_COUNT_MISMATCH")
        if src == "heuristic":
            codes.append("SKU_NO_SILICON_RECEIPT")
        return {
            "sku_key": sku_key,
            "name": name,
            "vendor_id": norm_v,
            "device_id": norm_d,
            "subsystem_id": norm_ssid,
            "xe_core_count": exp_xe if xe_core_count is None else xe_core_count,
            "pci_id_verified": verified,
            "disambiguated_by": [f"device_id:{norm_d}"],
            "estimate_source": src,
            "finding_codes": codes,
        }
    if norm_d in B65_SUPER_CANDIDATE_DEVICE_IDS:
        allowlist = (
            B65_SUPER_KNOWN_SSIDS
            if known_b65_super_ssids is None
            else frozenset(s for raw in known_b65_super_ssids if (s := _normalize_ssid(raw)) is not None)
        )
        if xe_core_count is not None and xe_core_count != 20:
            return {
                "sku_key": "unknown_g31",
                "name": f"Unknown Intel BMG-G31 ({norm_d}, {xe_core_count} Xe)",
                "vendor_id": norm_v,
                "device_id": norm_d,
                "subsystem_id": norm_ssid,
                "xe_core_count": xe_core_count,
                "pci_id_verified": False,
                "disambiguated_by": [],
                "estimate_source": "heuristic",
                "finding_codes": ["UNKNOWN_G31_SKU"],
            }
        if xe_core_count is None:
            return {
                "sku_key": "bmg_g31_b65_unverified",
                "name": "Intel Arc Pro B65 (unverified bin)",
                "vendor_id": norm_v,
                "device_id": norm_d,
                "subsystem_id": norm_ssid,
                "xe_core_count": None,
                "pci_id_verified": False,
                "disambiguated_by": [],
                "estimate_source": "heuristic",
                "finding_codes": ["XE_CORE_COUNT_UNAVAILABLE"],
            }
        signals: list[str] = []
        ssid_match = norm_ssid is not None and norm_ssid in allowlist
        if ssid_match:
            signals.append("subsystem_id_allowlist")
        if max_boost_mhz is not None and max_boost_mhz >= B65_SUPER_MIN_BOOST_MHZ:
            signals.append(f"max_boost_mhz>={B65_SUPER_MIN_BOOST_MHZ}")
        if power_limit_default_w is not None and power_limit_default_w >= B65_SUPER_MIN_POWER_LIMIT_W:
            signals.append(f"power_limit_default_w>={B65_SUPER_MIN_POWER_LIMIT_W}")
        if signals:
            codes.append("B65_SUPER_PCI_ID_UNVERIFIED")
            if not ssid_match:
                codes.append("SKU_DISAMBIGUATED_BY_POWER_CLOCK")
            if norm_d in ("0xe220", "0xe221"):
                codes.append("B65_SUPER_CANDIDATE_G31_ID")
            if card_count >= 2 and power_limit_default_w is not None and power_limit_default_w >= B65_SUPER_RACK_POWER_WARN_W:
                codes.append("B65_SUPER_TBP_THERMAL_CHECK")
            if sustained_clock_mhz is not None and sustained_clock_mhz < B65_SUPER_THROTTLE_WARN_MHZ:
                codes.append("B65_SUPER_CLOCK_THROTTLE")
            codes.append("SKU_NO_SILICON_RECEIPT")
            return {
                "sku_key": "bmg_g31_b65_super",
                "name": "Intel Arc Pro B65 Super",
                "vendor_id": norm_v,
                "device_id": norm_d,
                "subsystem_id": norm_ssid,
                "xe_core_count": 20,
                "pci_id_verified": False,
                "disambiguated_by": signals,
                "estimate_source": "heuristic",
                "finding_codes": codes,
            }
        if norm_d == "0xe222":
            return {
                "sku_key": "bmg_g31_b65",
                "name": "Intel Arc Pro B65",
                "vendor_id": norm_v,
                "device_id": norm_d,
                "subsystem_id": norm_ssid,
                "xe_core_count": 20,
                "pci_id_verified": True,
                "disambiguated_by": ["device_id:0xe222"],
                "estimate_source": "heuristic",
                "finding_codes": ["SKU_NO_SILICON_RECEIPT"],
            }
        return {
            "sku_key": "bmg_g31_b65_unverified",
            "name": "Intel Arc Pro B65 (unverified bin)",
            "vendor_id": norm_v,
            "device_id": norm_d,
            "subsystem_id": norm_ssid,
            "xe_core_count": 20,
            "pci_id_verified": False,
            "disambiguated_by": [],
            "estimate_source": "heuristic",
            "finding_codes": ["UNKNOWN_G31_CANDIDATE_ID", "SKU_NO_SILICON_RECEIPT"],
        }
    return {
        "sku_key": "unknown_intel",
        "name": f"Unknown Intel GPU ({norm_d})",
        "vendor_id": norm_v,
        "device_id": norm_d,
        "subsystem_id": norm_ssid,
        "xe_core_count": xe_core_count,
        "pci_id_verified": False,
        "disambiguated_by": [],
        "estimate_source": "heuristic",
        "finding_codes": ["UNKNOWN_INTEL_DEVICE_ID"],
    }


def verify_win11_9261_sha512_prefix(
    version: str,
    *,
    installer_sha512: str | None = None,
    driver_date: str | None = None,
) -> dict[str, Any]:
    """Prefix-only SHA-512 verifier stub for Win11 32.0.101.9261 Beta vs WHQL."""
    vt = parse_version_tuple(version)
    out: dict[str, Any] = {
        "version": version,
        "hash_stub_mode": "prefix_only_8hex",
        "whql_9261_verified": None,
        "beta_9261_collision_risk": False,
        "date_valid": None,
        "status": "ok",
        "reason": "Version is not 32.0.101.9261.",
    }
    if not vt or len(vt) < 4 or vt[:4] != (32, 0, 101, 9261):
        return out
    date_bad = False
    if driver_date is not None:
        ds = driver_date.strip()
        if _ISO_DATE_RE.fullmatch(ds):
            out["date_valid"] = ds >= WIN11_9261_WHQL_MIN_DATE
            date_bad = not out["date_valid"]
        else:
            out["date_valid"] = False
            date_bad = True
    if not isinstance(installer_sha512, str) or not _HEX128_RE.fullmatch(installer_sha512.strip()):
        out["beta_9261_collision_risk"] = True
        out["status"] = "fail" if date_bad else "warn"
        out["reason"] = "Win11 9261 requires a 128-hex SHA-512 to distinguish Beta (6284674a...) from WHQL (002106c0...)."
        return out
    digest = installer_sha512.strip().lower()
    if digest.startswith(WIN11_9261_BETA_SHA512_PREFIX):
        out["whql_9261_verified"] = False
        out["beta_9261_collision_risk"] = True
        out["status"] = "fail"
        out["reason"] = "Matched Dec 2 Beta 9261 SHA-512 prefix (6284674a...); Dec 10 WHQL (002106c0...) required."
        return out
    if digest.startswith(WIN11_9261_WHQL_SHA512_PREFIX):
        if date_bad:
            out["whql_9261_verified"] = False
            out["beta_9261_collision_risk"] = True
            out["status"] = "fail"
            out["reason"] = f"WHQL SHA-512 prefix matched, but driver_date={driver_date!r} precedes {WIN11_9261_WHQL_MIN_DATE}."
            return out
        out["whql_9261_verified"] = True
        out["status"] = "ok"
        out["reason"] = "Matched Dec 10 WHQL 9261 SHA-512 prefix (002106c0...)."
        return out
    out["whql_9261_verified"] = False
    out["beta_9261_collision_risk"] = True
    out["status"] = "fail" if date_bad else "warn"
    out["reason"] = f"Unrecognized Win11 9261 SHA-512 prefix ({digest[:8]}...)."
    return out


def _is_openvino_path(path_str: str | None) -> bool:
    return bool(path_str and "openvino" in str(path_str).lower())


def _discover_openvino_ze_loaders(env: dict[str, str], is_windows: bool) -> list[str]:
    """Read-only scan of PATH/LD_LIBRARY_PATH for OpenVINO-bundled Level Zero loaders (#194267)."""
    raw_var = env.get("PATH", "") if is_windows else env.get("LD_LIBRARY_PATH", "")
    if not raw_var:
        return []
    sep = ";" if is_windows else os.pathsep
    hits: list[str] = []
    seen: set[str] = set()
    for entry in raw_var.split(sep):
        cleaned = entry.strip().strip('"')
        if not cleaned or not _is_openvino_path(cleaned):
            continue
        dpath = Path(cleaned)
        if not dpath.is_dir():
            continue
        if is_windows:
            cand = dpath / "ze_loader.dll"
            if cand.is_file():
                s = str(cand)
                if s not in seen:
                    seen.add(s)
                    hits.append(s)
        else:
            try:
                for p in sorted(dpath.iterdir()):
                    if p.name == "libze_loader.so" or p.name.startswith("libze_loader.so."):
                        s = str(p)
                        if s not in seen:
                            seen.add(s)
                            hits.append(s)
            except OSError:
                continue
    return hits


def _check_b65_super_disambiguation(rep: Any) -> dict[str, Any]:
    """Check only colliding 0xE220/0xE221/0xE222 GPUs; never misclassify B70 (0xE223)."""
    gpus = list(getattr(rep, "gpus", ()) or ())
    candidates = []
    for g in gpus:
        vendor = _normalize_pci_hex16(str(getattr(g, "vendor", "")))
        device = _normalize_pci_hex16(str(getattr(g, "device", "")))
        if vendor == "0x8086" and device in B65_SUPER_CANDIDATE_DEVICE_IDS:
            candidates.append((g, device))
    if not candidates:
        return _check(
            "b65_super_disambiguation",
            "pass",
            "No colliding 0xE220/0xE221/0xE222 GPU detected (B65 Super PCI ID remains unverified).",
            "",
            {
                "colliding_candidates": 0,
                "b70_count": int(getattr(rep, "b70_count", 0) or 0),
                "b65_super_unverified": True,
            },
        )
    warn_codes = {
        "UNKNOWN_G31_SKU",
        "XE_CORE_COUNT_UNAVAILABLE",
        "UNKNOWN_G31_CANDIDATE_ID",
        "B65_SUPER_TBP_THERMAL_CHECK",
        "B65_SUPER_CLOCK_THROTTLE",
    }
    results: list[dict[str, Any]] = []
    has_warn = False
    for g, dev in candidates:
        xe_cores = getattr(g, "xe_core_count", None)
        if xe_cores is None:
            xe_cores = getattr(g, "xe_cores", None)
        ident = identify_battlemage_sku(
            "0x8086",
            dev,
            xe_core_count=xe_cores,
            subsystem_id=getattr(g, "subsystem_id", None),
            max_boost_mhz=getattr(g, "max_boost_mhz", None),
            power_limit_default_w=getattr(g, "power_limit_default_w", None),
            sustained_clock_mhz=getattr(g, "sustained_clock_mhz", None),
            card_count=len(candidates),
        )
        results.append(ident)
        if any(code in warn_codes for code in ident["finding_codes"]):
            has_warn = True
    names = ", ".join(f"{r['name']} ({r['device_id']})" for r in results)
    return _check(
        "b65_super_disambiguation",
        "warn" if has_warn else "pass",
        f"Disambiguated {len(results)} colliding BMG-G31 candidate(s): {names}.",
        "Confirm exact retail PCI/subsystem ID and xe_core_count via lspci -d 8086: -nnvv / xpu-smi."
        if has_warn else "",
        {
            "colliding_candidates": len(results),
            "b65_super_unverified": True,
            "candidates": results,
        },
    )


def _check_ze_loader_conflict(
    rep: Any,
    is_windows: bool,
    ze_loader_probe: Callable[[], dict[str, Any] | None] | None,
    *,
    env: dict[str, str] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    min_str = ".".join(str(x) for x in WIN11_ZE_LOADER_EXPECTED_MIN)
    eff_env = os.environ if env is None else env
    tracing_enabled = (eff_env.get("ZE_ENABLE_TRACING_LAYER") or "").strip().lower() in _TRUTHY_ENV
    if not is_windows and ze_loader_probe is None:
        ov_hits = _discover_openvino_ze_loaders(eff_env, False)
        if ov_hits:
            sev = "fail" if tracing_enabled else "warn"
            return _check(
                "ze_loader_conflict",
                sev,
                f"OpenVINO 2026.5 Level Zero loader collision detected ({', '.join(ov_hits)}; bug #194267 with ze_tracing_layer).",
                "Remove OpenVINO's libze_loader.so from LD_LIBRARY_PATH and pin Intel's bundled loader (>= 1.37.0).",
                {
                    "expected_system32_min": min_str,
                    "openvino_conflict_194267": True,
                    "openvino_paths": ov_hits,
                },
            )
        return _check(
            "ze_loader_conflict",
            "skip",
            "Win11 ze_loader.dll shadowing check skipped on non-Windows OS.",
            "",
            {
                "expected_system32_min": min_str,
                "openvino_conflict_194267": False,
                "stale_lte_1_32": False,
                "below_recommended_1_37_0": False,
            },
        )
    openvino_paths: list[str] = []
    if ze_loader_probe is not None:
        probe = ze_loader_probe() or {}
        system32 = probe.get("system32")
        bundled = probe.get("bundled")
        raw_ov = probe.get("openvino")
        if isinstance(raw_ov, list):
            for item in raw_ov:
                if isinstance(item, str) and item.strip():
                    openvino_paths.append(item.strip())
                elif isinstance(item, dict) and item.get("path"):
                    openvino_paths.append(str(item["path"]))
    elif sys.platform == "win32":
        sys_path = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "ze_loader.dll"
        system32 = inspect_windows_dll(sys_path) if sys_path.is_file() else None
        bundled = None
        candidates: list[Path] = []
        sel_root = getattr(rep, "selected_engine_root", None)
        if sel_root:
            candidates.extend([Path(sel_root) / "bin" / "ze_loader.dll", Path(sel_root) / "lib" / "ze_loader.dll"])
        active = getattr(rep, "ze_loader", None)
        if active:
            candidates.append(Path(active))
        for cand in candidates:
            if cand.is_file():
                try:
                    same = sys_path.is_file() and cand.resolve() == sys_path.resolve()
                except OSError:
                    same = str(cand).lower() == str(sys_path).lower()
                if not same:
                    bundled = inspect_windows_dll(cand)
                    break
        openvino_paths = _discover_openvino_ze_loaders(eff_env, True)
    else:
        return _check(
            "ze_loader_conflict",
            "skip",
            "Win11 ze_loader.dll inspection unavailable outside native win32.",
            "",
            {
                "expected_system32_min": min_str,
                "openvino_conflict_194267": False,
                "stale_lte_1_32": False,
                "below_recommended_1_37_0": False,
            },
        )

    def _missing_exports(entry: dict[str, Any] | None) -> list[str]:
        if not entry:
            return []
        exps = entry.get("exports")
        if exps is None:
            return []
        exp_set = set(exps)
        return [name for name in REQUIRED_L0_EXPORTS if name not in exp_set]

    active_entry = bundled if bundled else system32
    active_exps = active_entry.get("exports") if isinstance(active_entry, dict) else None
    if isinstance(active_exps, list):
        active_exp_set = set(active_exps)
        export_count: int | None = len(active_exps)
        required_present: list[str] | None = [name for name in REQUIRED_L0_EXPORTS if name in active_exp_set]
        missing_required: list[str] | None = [name for name in REQUIRED_L0_EXPORTS if name not in active_exp_set]
    else:
        export_count = None
        required_present = None
        missing_required = None

    active_ver_str = (active_entry.get("version") if isinstance(active_entry, dict) else None)
    active_tup = parse_version_tuple(active_ver_str)
    stale_lte_1_32 = bool(active_tup and len(active_tup) >= 2 and active_tup[:2] <= ZE_LOADER_STALE_MAX_MAJOR_MINOR)
    below_recommended_1_37_0 = bool(
        active_tup and len(active_tup) >= 2 and active_tup[:2] < ZE_LOADER_RECOMMENDED_MAJOR_MINOR
    )
    active_is_openvino = bool(isinstance(active_entry, dict) and _is_openvino_path(active_entry.get("path")))
    openvino_conflict_194267 = bool(openvino_paths or active_is_openvino)

    details = {
        "expected_system32_min": min_str,
        "required_exports": list(REQUIRED_L0_EXPORTS),
        "export_count": export_count,
        "required_exports_present": required_present,
        "missing_required_exports": missing_required,
        "openvino_conflict_194267": openvino_conflict_194267,
        "stale_lte_1_32": stale_lte_1_32,
        "below_recommended_1_37_0": below_recommended_1_37_0,
        "system32": _compact_dll_info(system32, verbose=verbose),
        "bundled": _compact_dll_info(bundled, verbose=verbose),
    }
    if openvino_paths:
        details["openvino_paths"] = openvino_paths
    if not system32 and not bundled:
        if openvino_conflict_194267:
            return _check(
                "ze_loader_conflict",
                "fail",
                f"Only OpenVINO-bundled ze_loader found ({', '.join(openvino_paths)}); #194267 crash risk with ze_tracing_layer.",
                "Isolate OpenVINO's ze_loader from PATH/LD_LIBRARY_PATH and install Intel's loader (>= 1.37.0).",
                details,
            )
        return _check(
            "ze_loader_conflict",
            "warn",
            "No ze_loader.dll found in System32 or engine bundle.",
            "Install the Intel Arc Pro Windows driver package providing System32\\ze_loader.dll (>= v1.2.3).",
            details,
        )

    bundled_missing = _missing_exports(bundled)
    sys_missing = _missing_exports(system32)
    b_ver = bundled.get("version") if bundled else None
    s_ver = system32.get("version") if system32 else None
    b_tup = parse_version_tuple(b_ver)
    s_tup = parse_version_tuple(s_ver)

    if openvino_conflict_194267 and (active_is_openvino or tracing_enabled):
        ov_desc = ", ".join(openvino_paths) if openvino_paths else str(active_entry.get("path"))
        return _check(
            "ze_loader_conflict",
            "fail",
            f"OpenVINO 2026.5 Level Zero loader collision ({ov_desc}); #194267 crash with ze_tracing_layer.",
            "Remove OpenVINO's bundled ze_loader from PATH/LD_LIBRARY_PATH and pin Intel's loader (>= 1.37.0).",
            details,
        )

    if bundled:
        if bundled_missing:
            return _check(
                "ze_loader_conflict",
                "fail",
                f"Bundled ze_loader.dll shadows System32 and lacks L0 exports: {', '.join(bundled_missing)}.",
                "Remove or rename the bundled ze_loader.dll so the process loads System32\\ze_loader.dll (>= v1.2.3).",
                {**details, "missing_exports": bundled_missing},
            )
        if b_tup and b_tup[:3] < WIN11_ZE_LOADER_EXPECTED_MIN:
            return _check(
                "ze_loader_conflict",
                "fail",
                f"Bundled ze_loader.dll ({b_ver}) shadows System32 ({s_ver or 'unknown'}) and is older than v{min_str}.",
                "Remove the stale bundled ze_loader.dll so System32\\ze_loader.dll (>= v1.2.3) is loaded.",
                details,
            )
        if system32 and (
            (b_ver and s_ver and b_tup != s_tup)
            or (
                not (b_ver and s_ver)
                and bundled.get("sha256")
                and system32.get("sha256")
                and bundled["sha256"] != system32["sha256"]
            )
        ):
            return _check(
                "ze_loader_conflict",
                "warn",
                f"Bundled ze_loader.dll ({b_ver or 'unknown'}) mismatches System32\\ze_loader.dll ({s_ver or 'unknown'}).",
                "Prefer System32\\ze_loader.dll (v1.2.3+) or align the bundled loader version to prevent ABI shadowing.",
                details,
            )
        if openvino_conflict_194267:
            return _check(
                "ze_loader_conflict",
                "warn",
                f"OpenVINO Level Zero loader present alongside bundled loader ({', '.join(openvino_paths)}; bug #194267).",
                "Remove OpenVINO's bundled ze_loader from PATH/LD_LIBRARY_PATH to prevent #194267 tracing collisions.",
                details,
            )
        return _check(
            "ze_loader_conflict",
            "pass",
            f"Bundled ze_loader.dll ({b_ver or 'verified'}) matches System32 with required L0 exports.",
            "",
            details,
        )

    # Only System32 exists
    if sys_missing:
        return _check(
            "ze_loader_conflict",
            "fail",
            f"System32\\ze_loader.dll is missing required L0 exports: {', '.join(sys_missing)}.",
            "Reinstall Intel Arc Pro Windows driver package providing ze_loader.dll v1.2.3+.",
            {**details, "missing_exports": sys_missing},
        )
    if s_tup and s_tup[:3] < WIN11_ZE_LOADER_EXPECTED_MIN:
        return _check(
            "ze_loader_conflict",
            "fail",
            f"System32\\ze_loader.dll ({s_ver}) is older than expected v{min_str}.",
            "Update the Intel Arc Pro Windows driver to obtain ze_loader.dll >= v1.2.3.",
            details,
        )
    if openvino_conflict_194267:
        return _check(
            "ze_loader_conflict",
            "warn",
            f"OpenVINO Level Zero loader present alongside System32 ({', '.join(openvino_paths)}; bug #194267).",
            "Remove OpenVINO's bundled ze_loader from PATH/LD_LIBRARY_PATH to prevent #194267 tracing collisions.",
            details,
        )
    return _check(
        "ze_loader_conflict",
        "pass",
        f"System32\\ze_loader.dll ({s_ver or 'present'}) active with no bundled shadowing.",
        "",
        details,
    )


def _check_l0_v2_env(env: dict[str, str], is_windows: bool) -> dict[str, Any]:
    sycl_v2 = env.get("SYCL_UR_USE_LEVEL_ZERO_V2")
    l0_v2 = env.get("L0_V2")
    truthy = {"1", "true", "yes", "on"}
    v2_on = (
        (sycl_v2 is not None and sycl_v2.strip().lower() in truthy)
        or (l0_v2 is not None and l0_v2.strip().lower() in truthy)
    )
    details = {"SYCL_UR_USE_LEVEL_ZERO_V2": sycl_v2, "L0_V2": l0_v2, "platform": "windows" if is_windows else "posix"}
    if not is_windows:
        if sycl_v2 is None and l0_v2 is None:
            return _check(
                "l0_v2_env",
                "skip",
                "SYCL_UR_USE_LEVEL_ZERO_V2 check applies primarily on Windows 11.",
                "",
                details,
            )
        return _check(
            "l0_v2_env",
            "pass",
            f"Level Zero v2 env set (SYCL_UR_USE_LEVEL_ZERO_V2={sycl_v2!r}, L0_V2={l0_v2!r}).",
            "",
            details,
        )
    if v2_on:
        return _check(
            "l0_v2_env",
            "warn",
            "Level Zero v2 adapter is enabled on Windows 11 (can cause instability).",
            'PowerShell 5.1: $env:SYCL_UR_USE_LEVEL_ZERO_V2 = "0" '
            '(persist: [Environment]::SetEnvironmentVariable("SYCL_UR_USE_LEVEL_ZERO_V2", "0", "User")).',
            details,
        )
    if sycl_v2 is not None and sycl_v2.strip() == "0":
        return _check(
            "l0_v2_env",
            "pass",
            "SYCL_UR_USE_LEVEL_ZERO_V2=0 is set (recommended stable Win11 setting).",
            "",
            details,
        )
    return _check(
        "l0_v2_env",
        "pass",
        'Level Zero v2 adapter is not enabled (Win11 PowerShell recommendation: $env:SYCL_UR_USE_LEVEL_ZERO_V2 = "0").',
        "",
        {**details, "recommended": "SYCL_UR_USE_LEVEL_ZERO_V2=0"},
    )


def _has_explicit_device_isolation(env: dict[str, str]) -> tuple[bool, list[str]]:
    active: list[str] = []
    sel = (env.get("ONEAPI_DEVICE_SELECTOR") or "").strip().lower()
    if sel and sel not in ("*", "level_zero:*", "level_zero:gpu", "level_zero:gpu:*"):
        active.append("ONEAPI_DEVICE_SELECTOR")
    mask = (env.get("ZE_AFFINITY_MASK") or "").strip()
    if mask and mask != "*":
        active.append("ZE_AFFINITY_MASK")
    return bool(active), active


def _check_issue_138123_2xbmg_igpu(rep: Any, env: dict[str, str], is_windows: bool) -> dict[str, Any]:
    gpus = list(getattr(rep, "gpus", ()) or ())
    bmg_gpus = []
    igpus = []
    for g in gpus:
        prof = getattr(g, "profile", None)
        key = getattr(prof, "key", "") if prof is not None else ""
        chip = str(getattr(prof, "chip", "") if prof is not None else "").upper()
        shared = bool(getattr(prof, "shared_memory", False)) if prof is not None else False
        vendor = str(getattr(g, "vendor", "")).lower()
        name = str(getattr(g, "name", ""))
        if key in _BMG_KEYS or chip.startswith("BMG") or getattr(g, "is_b70", False):
            bmg_gpus.append(g)
        elif vendor == "0x8086" and (shared or bool(_IGPU_NAME_RE.search(name))):
            igpus.append(g)

    isolated, active_vars = _has_explicit_device_isolation(env)
    details = {
        "bmg_count": len(bmg_gpus),
        "bmg_indices": [g.index for g in bmg_gpus],
        "igpu_count": len(igpus),
        "igpu_indices": [g.index for g in igpus],
        "isolated": isolated,
        "isolation_vars": active_vars,
    }
    if len(bmg_gpus) >= 2 and len(igpus) >= 1:
        bmg_sel = ";".join(f"level_zero:{g.index}" for g in bmg_gpus)
        bmg_mask = ",".join(str(g.index) for g in bmg_gpus)
        if not isolated:
            remediation = (
                f'Isolate discrete Battlemage GPUs from the iGPU (Intel #138123): '
                f'set ONEAPI_DEVICE_SELECTOR="{bmg_sel}" or ZE_AFFINITY_MASK="{bmg_mask}" '
                f"(verify ordinals with sycl-ls), or disable the iGPU in BIOS."
                if is_windows
                else f"Isolate discrete Battlemage GPUs from the iGPU (Intel #138123): "
                f"export ONEAPI_DEVICE_SELECTOR='{bmg_sel}' or export ZE_AFFINITY_MASK='{bmg_mask}', "
                f"or disable the iGPU in BIOS."
            )
            return _check(
                "issue_138123_2xbmg_igpu",
                "warn",
                f"Intel #138123 hazard: {len(bmg_gpus)}x BMG + {len(igpus)} active Intel iGPU without device isolation.",
                remediation,
                details,
            )
        return _check(
            "issue_138123_2xbmg_igpu",
            "pass",
            f"Intel #138123 topology ({len(bmg_gpus)}x BMG + {len(igpus)} iGPU) is isolated via {', '.join(active_vars)}.",
            "",
            details,
        )
    return _check(
        "issue_138123_2xbmg_igpu",
        "pass",
        "No Intel #138123 2x BMG + iGPU topology hazard detected.",
        "",
        details,
    )


def _check_whea_17(
    is_windows: bool,
    whea_probe: Callable[[], dict[str, Any] | None] | None,
) -> dict[str, Any]:
    if whea_probe is not None:
        res = whea_probe() or {"skipped": True, "reason": "empty probe result", "count": None}
    elif not is_windows:
        return _check(
            "whea_17_cold_ramp",
            "skip",
            "Windows Event Log WHEA-Logger Event ID 17 check skipped on non-Windows OS.",
            "",
            {"event_id": 17, "provider": "WHEA-Logger"},
        )
    elif sys.platform != "win32":
        return _check(
            "whea_17_cold_ramp",
            "skip",
            "Windows Event Log unavailable outside native win32.",
            "",
            {"event_id": 17, "provider": "WHEA-Logger"},
        )
    else:
        res = _read_whea_17_events(timeout_s=2.5)

    if res.get("skipped"):
        return _check(
            "whea_17_cold_ramp",
            "skip",
            f"WHEA-Logger Event ID 17 check skipped ({res.get('reason') or 'unavailable'}).",
            "",
            {"event_id": 17, "provider": "WHEA-Logger", **res},
        )
    count = int(res.get("count") or 0)
    win_days = res.get("window_days")
    total_sample = res.get("total_sample_count")
    raw_newest = res.get("newest_event_utc") or res.get("latest_timestamp")
    newest_utc = raw_newest.strip() if isinstance(raw_newest, str) and raw_newest.strip() else None
    details = {
        "event_id": 17,
        "provider": "Microsoft-Windows-WHEA-Logger",
        "providers_queried": list(res.get("providers") or ("Microsoft-Windows-WHEA-Logger", "WHEA-Logger")),
        "count": count,
        "recent_count": int(res.get("recent_count") if res.get("recent_count") is not None else count),
        "total_sample_count": total_sample,
        "total_sample_capped_at": res.get("total_sample_capped_at"),
        "window_days": win_days,
        "capped_at": res.get("capped_at"),
        "newest_event_utc": newest_utc,
    }
    newest_note = f" Newest event: {newest_utc}." if newest_utc else ""
    if count == 0:
        if isinstance(total_sample, int) and total_sample > 0:
            cap_note = "+" if res.get("total_sample_capped_at") and total_sample >= res["total_sample_capped_at"] else ""
            win_note = f"in the last {win_days} day(s)" if win_days else "recently"
            return _check(
                "whea_17_cold_ramp",
                "pass",
                f"No WHEA-Logger Event ID 17 errors {win_note} ({total_sample}{cap_note} older event(s) retained in System log).{newest_note}",
                "",
                details,
            )
        win_note = f"in the last {win_days} day(s)" if win_days else "recently"
        return _check(
            "whea_17_cold_ramp",
            "pass",
            f"No WHEA-Logger Event ID 17 PCIe corrected errors detected {win_note}.",
            "",
            details,
        )
    if count <= 3:
        return _check(
            "whea_17_cold_ramp",
            "warn",
            f"Detected {count} recent WHEA-Logger Event ID 17 PCIe corrected hardware error(s).{newest_note}",
            "Check GPU riser/slot seating, test PCIe Gen4 link speed, and disable ASPM during cold-ramp validation.",
            details,
        )
    return _check(
        "whea_17_cold_ramp",
        "fail",
        f"Detected {count} recent WHEA-Logger Event ID 17 PCIe corrected hardware errors (cold-ramp instability risk).{newest_note}",
        "Inspect PCIe slot/riser seating, lock link speed to Gen4 in BIOS, disable PCIe ASPM, and check PSU cables.",
        details,
    )


def _read_win11_pcie_aspm_ac(*, timeout_s: float = 2.5, force_refresh: bool = False) -> dict[str, Any]:
    """Bounded read-only query of Windows PCIe Link State Power Management (ASPM) AC index."""
    global _aspm_cache
    if sys.platform != "win32":
        return {"skipped": True, "reason": "non-win32", "ac_index": None}
    now = time.monotonic()
    with _aspm_cache_lock:
        if not force_refresh and _aspm_cache is not None and (now - _aspm_cache[0]) < _ASPM_CACHE_TTL_S:
            return dict(_aspm_cache[1])
    bounded = min(max(0.1, float(timeout_s)), 3.0)
    cmd = ["powercfg", "/q", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "ASPM"]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=bounded,
        )
    except subprocess.TimeoutExpired:
        return {"skipped": True, "reason": f"powercfg timed out after {bounded:.1f}s", "ac_index": None}
    except PermissionError:
        return {"skipped": True, "reason": "access denied querying powercfg ASPM", "ac_index": None}
    except (OSError, UnicodeError) as exc:
        return {"skipped": True, "reason": str(exc), "ac_index": None}
    stderr = proc.stderr if isinstance(proc.stderr, str) else ""
    rc = proc.returncode
    if not isinstance(rc, int) or isinstance(rc, bool) or rc != 0:
        reason = (stderr or f"powercfg exited {rc}").strip()
        res = {"skipped": True, "reason": reason, "ac_index": None}
    else:
        stdout = proc.stdout if isinstance(proc.stdout, str) else ""
        m = _ASPM_AC_RE.search(stdout)
        if not m:
            res = {"skipped": True, "reason": "AC ASPM setting index not found in powercfg output", "ac_index": None}
        else:
            ac_index = int(m.group(1), 16)
            res = {
                "skipped": False,
                "ac_index": ac_index,
                "ac_hex": hex(ac_index),
                "mode": _ASPM_MODE_NAMES.get(ac_index, f"unknown ({hex(ac_index)})"),
            }
    with _aspm_cache_lock:
        _aspm_cache = (time.monotonic(), dict(res))
    return res


def _check_win11_pcie_aspm_ac(
    is_windows: bool,
    aspm_probe: Callable[[], dict[str, Any] | None] | None,
) -> dict[str, Any]:
    if aspm_probe is not None:
        res = aspm_probe() or {"skipped": True, "reason": "empty probe result", "ac_index": None}
    elif not is_windows:
        return _check(
            "win11_pcie_aspm_ac",
            "skip",
            "Windows PCIe ASPM AC power policy check skipped on non-Windows OS.",
            "",
            {"setting": "SUB_PCIEXPRESS ASPM"},
        )
    elif sys.platform != "win32":
        return _check(
            "win11_pcie_aspm_ac",
            "skip",
            "Windows powercfg unavailable outside native win32.",
            "",
            {"setting": "SUB_PCIEXPRESS ASPM"},
        )
    else:
        res = _read_win11_pcie_aspm_ac(timeout_s=2.5)

    if res.get("skipped"):
        return _check(
            "win11_pcie_aspm_ac",
            "skip",
            f"Win11 PCIe ASPM AC check skipped ({res.get('reason') or 'unavailable'}).",
            "",
            {"setting": "SUB_PCIEXPRESS ASPM", **res},
        )
    raw_idx = res.get("ac_index")
    if isinstance(raw_idx, str):
        ac_index = int(raw_idx, 16) if raw_idx.lower().startswith("0x") else int(raw_idx)
    else:
        ac_index = int(raw_idx)
    mode = res.get("mode") or _ASPM_MODE_NAMES.get(ac_index, f"unknown ({hex(ac_index)})")
    details = {"setting": "SUB_PCIEXPRESS ASPM", "ac_index": ac_index, "ac_hex": hex(ac_index), "mode": mode}
    if ac_index == 0:
        return _check(
            "win11_pcie_aspm_ac",
            "pass",
            "Win11 PCIe ASPM AC setting is 0x0 (Off).",
            "",
            details,
        )
    if ac_index in (1, 2):
        return _check(
            "win11_pcie_aspm_ac",
            "warn",
            f"Win11 PCIe ASPM AC setting is {hex(ac_index)} ({mode}); {mode} ASPM explains WHEA Event 17 corrected PCIe errors during cold-ramp probes (Dell T2 saw 11,802 cumulative WHEA-17 errors including 6,837 in R6 probes vs 0 on sustained 64K/128K runs).",
            _ASPM_REMEDIATION,
            details,
        )
    return _check(
        "win11_pcie_aspm_ac",
        "warn",
        f"Win11 PCIe ASPM AC setting is {hex(ac_index)} ({mode}); recommend 0x0 (Off) to avoid cold-ramp WHEA-17 errors.",
        _ASPM_REMEDIATION,
        details,
    )


def _check_neo_cache_dir(
    env: dict[str, str],
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    raw = env.get("NEO_CACHE_DIR")
    if not raw or not raw.strip():
        return _check(
            "neo_cache_dir",
            "skip",
            "NEO_CACHE_DIR is not set (Intel runtime uses default user cache directory).",
            "",
            {"configured": False, "path": None},
        )
    path = Path(raw.strip()).expanduser()
    usage_fn = disk_usage_fn or shutil.disk_usage
    details: dict[str, Any] = {"configured": True, "path": str(path), "exists": path.exists(), "writable": False, "free_gib": None}
    if path.exists():
        if not path.is_dir():
            return _check(
                "neo_cache_dir",
                "fail",
                f"NEO_CACHE_DIR ({path}) exists but is not a directory.",
                "Point NEO_CACHE_DIR to a writable directory on an NVMe volume.",
                details,
            )
        try:
            with tempfile.NamedTemporaryFile(dir=path, prefix=".b70_neo_probe_", delete=True) as tmp:
                tmp.write(b"1")
                tmp.flush()
            details["writable"] = True
        except OSError as exc:
            details["error"] = str(exc)
            return _check(
                "neo_cache_dir",
                "fail",
                f"NEO_CACHE_DIR ({path}) is not writable.",
                f"Grant write permission to {path} or point NEO_CACHE_DIR to a writable directory.",
                details,
            )
        probe_dir = path
    else:
        parent = path.parent
        if not parent.exists() or not parent.is_dir():
            return _check(
                "neo_cache_dir",
                "fail",
                f"NEO_CACHE_DIR ({path}) and its parent directory do not exist.",
                f"Create {path} on a writable NVMe volume.",
                details,
            )
        try:
            with tempfile.NamedTemporaryFile(dir=parent, prefix=".b70_neo_probe_", delete=True):
                pass
            details["parent_writable"] = True
        except OSError as exc:
            details["error"] = str(exc)
            return _check(
                "neo_cache_dir",
                "fail",
                f"NEO_CACHE_DIR ({path}) does not exist and parent {parent} is not writable.",
                f"Create {path} with write permissions or choose a writable NEO_CACHE_DIR.",
                details,
            )
        return _check(
            "neo_cache_dir",
            "warn",
            f"NEO_CACHE_DIR ({path}) does not exist yet (parent is writable).",
            f"Create the directory ahead of launch so kernel cache writes succeed ({path}).",
            details,
        )

    try:
        free_bytes = int(usage_fn(probe_dir).free)
        free_gib = round(free_bytes / (1024**3), 2)
        details["free_gib"] = free_gib
    except OSError as exc:
        details["error"] = str(exc)
        return _check(
            "neo_cache_dir",
            "warn",
            f"NEO_CACHE_DIR ({path}) is writable, but free space could not be queried.",
            "Verify sufficient NVMe free space (>= 1 GiB) for compiled GPU kernel caches.",
            details,
        )
    if free_gib < 0.25:
        return _check(
            "neo_cache_dir",
            "fail",
            f"NEO_CACHE_DIR ({path}) is nearly full ({free_gib:.2f} GiB free).",
            "Free disk space or relocate NEO_CACHE_DIR to an NVMe drive with >= 2 GiB free.",
            details,
        )
    if free_gib < 1.0:
        return _check(
            "neo_cache_dir",
            "warn",
            f"NEO_CACHE_DIR ({path}) has low free space ({free_gib:.2f} GiB free).",
            "Free disk space or relocate NEO_CACHE_DIR to keep >= 1 GiB free for kernel caches.",
            details,
        )
    return _check(
        "neo_cache_dir",
        "pass",
        f"NEO_CACHE_DIR ({path}) exists, is writable, and has {free_gib:.2f} GiB free.",
        "",
        details,
    )


def _gpu_total_vram_mb(rep: Any) -> int:
    total_gib = 0.0
    for g in getattr(rep, "gpus", ()) or ():
        prof = getattr(g, "profile", None)
        if prof is not None and getattr(prof, "shared_memory", False):
            continue
        vg = float(getattr(g, "vram_gib", 0.0) or 0.0)
        if vg > 0:
            total_gib += vg
    return int(round(total_gib * 1024))


def _read_windows_pagefile_system_managed() -> bool | None:
    """Read Windows HKLM PagingFiles registry value to detect system-managed auto-grow pagefiles."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None
    reg_path = r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, reg_path) as key:
            raw, _ = winreg.QueryValueEx(key, "PagingFiles")
    except OSError:
        return None
    entries = [str(x).strip() for x in raw] if isinstance(raw, (list, tuple)) else ([str(raw).strip()] if raw else [])
    entries = [e for e in entries if e]
    if not entries:
        return False
    for entry in entries:
        low = entry.lower()
        if low.startswith("?:"):
            return True
        parts = entry.split()
        if len(parts) >= 3 and parts[-2:] == ["0", "0"]:
            return True
    return False


def _check_win11_wddm_commit_budget(
    rep: Any,
    is_windows: bool,
    commit_probe: Callable[[], dict[str, int | str | None] | None] | None,
    *,
    vram_mb: float | None = None,
    vmm_reserved_va_mb: float = 0.0,
    hpc_budget_mb: float = DEFAULT_HPC_BUDGET_MB,
) -> dict[str, Any]:
    eff_vram_mb = int(math.ceil(vram_mb)) if vram_mb is not None else _gpu_total_vram_mb(rep)
    if not is_windows and commit_probe is None and vram_mb is None:
        req_preview = compute_win11_commit_budget_mb(eff_vram_mb, vmm_reserved_va_mb, hpc_budget_mb) if eff_vram_mb > 0 else None
        return _check(
            "win11_wddm_commit_budget",
            "skip",
            "Dell T2 Win11 WDDM commit budget check skipped on non-Windows OS.",
            "",
            {
                "formula": DELL_T2_COMMIT_FORMULA,
                "vram_mb": eff_vram_mb,
                "vmm_reserved_va_mb": int(math.ceil(vmm_reserved_va_mb)),
                "hpc_budget_mb": int(math.ceil(hpc_budget_mb)),
                "required_commit_mb": req_preview,
            },
        )
    if eff_vram_mb <= 0:
        eff_vram_mb = 32768
        baseline_note = True
    else:
        baseline_note = False
    required_mb = compute_win11_commit_budget_mb(eff_vram_mb, vmm_reserved_va_mb, hpc_budget_mb)
    status_info = commit_probe() if commit_probe is not None else (
        read_commit_status_mb() if sys.platform == "win32" else None
    )
    details: dict[str, Any] = {
        "formula": DELL_T2_COMMIT_FORMULA,
        "vram_mb": eff_vram_mb,
        "vmm_reserved_va_mb": int(math.ceil(vmm_reserved_va_mb)),
        "hpc_budget_mb": int(math.ceil(hpc_budget_mb)),
        "fixed_overhead_mb": DEFAULT_FIXED_OVERHEAD_MB,
        "required_commit_mb": required_mb,
        "commit_limit_mb": None,
        "commit_avail_mb": None,
        "phys_total_mb": None,
        "assumed_single_b70_baseline": baseline_note,
    }
    if not status_info or status_info.get("commit_limit_mb") is None:
        return _check(
            "win11_wddm_commit_budget",
            "skip",
            f"OS commit limit unavailable (Dell T2 formula requires {required_mb} MiB for {eff_vram_mb} MiB VRAM).",
            "",
            details,
        )
    limit_mb = int(status_info["commit_limit_mb"])
    avail_mb = int(status_info["commit_avail_mb"]) if status_info.get("commit_avail_mb") is not None else None
    phys_mb = int(status_info["phys_total_mb"]) if status_info.get("phys_total_mb") is not None else None
    if "pagefile_system_managed" in status_info and status_info.get("pagefile_system_managed") is not None:
        pf_managed: bool | None = bool(status_info["pagefile_system_managed"])
    elif sys.platform == "win32" and is_windows:
        pf_managed = _read_windows_pagefile_system_managed()
    else:
        pf_managed = None
    pagefile_total_gib = round(max(0, limit_mb - phys_mb) / 1024.0, 1) if phys_mb is not None else None
    details.update({
        "commit_limit_mb": limit_mb,
        "commit_avail_mb": avail_mb,
        "phys_total_mb": phys_mb,
        "pagefile_total_gib": pagefile_total_gib,
        "pagefile_system_managed": pf_managed,
        "source": status_info.get("source"),
    })
    pf_note = (
        " Windows system-managed pagefile auto-grows under load (up to available disk / OS cap)."
        if pf_managed is True
        else ""
    )
    if limit_mb < required_mb:
        deficit_mb = required_mb - limit_mb
        details["deficit_mb"] = deficit_mb
        return _check(
            "win11_wddm_commit_budget",
            "fail",
            f"OS commit limit {limit_mb} MiB < required {required_mb} MiB (short by {deficit_mb} MiB).{pf_note}",
            _pagefile_remediation_mb(required_mb, phys_mb, deficit_mb, system_managed=pf_managed),
            details,
        )
    if avail_mb is not None and avail_mb < required_mb:
        avail_deficit_mb = required_mb - avail_mb
        details["avail_deficit_mb"] = avail_deficit_mb
        return _check(
            "win11_wddm_commit_budget",
            "warn",
            f"Available commit {avail_mb} MiB < required {required_mb} MiB (commit limit {limit_mb} MiB is sufficient).{pf_note}",
            _pagefile_remediation_mb(required_mb, phys_mb, avail_deficit_mb, system_managed=pf_managed)
            + " Or close memory-heavy apps before loading.",
            details,
        )
    return _check(
        "win11_wddm_commit_budget",
        "pass",
        f"OS commit budget OK: {limit_mb} MiB limit ({avail_mb if avail_mb is not None else '?'} MiB avail) >= {required_mb} MiB required.{pf_note}",
        "",
        details,
    )


def _read_windows_amd_opencl_pal_info(rep: Any) -> list[dict[str, Any]]:
    """Passively inspect Windows OpenCL ICD registry and AMD display adapters without loading DLLs."""
    entries: list[dict[str, Any]] = []
    if sys.platform != "win32":
        return entries
    sys_root = Path(os.environ.get("SystemRoot") or r"C:\Windows")
    sys32 = sys_root / "System32"
    try:
        import winreg
    except ImportError:
        winreg = None  # type: ignore[assignment]

    if winreg is not None:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _OPENCL_VENDORS_REG_KEY) as vendors:
                idx = 0
                while idx < 64:
                    try:
                        val_name, val_data, _ = winreg.EnumValue(vendors, idx)
                    except OSError:
                        break
                    idx += 1
                    if "amdocl" not in val_name.lower():
                        continue
                    dll_path = Path(val_name)
                    if not dll_path.is_absolute():
                        dll_path = sys32 / val_name
                    ver = _win_file_version(dll_path) if dll_path.is_file() else None
                    entries.append({
                        "platform": "AMD Accelerated Parallel Processing",
                        "vendor": "0x1002",
                        "icd_dll": str(dll_path),
                        "icd_disabled": bool(val_data),
                        "driver_version": ver or "",
                        "os": "windows",
                        "source": "registry_opencl_vendors",
                    })
        except OSError:
            pass

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_REG_KEY) as root:
                idx = 0
                while idx < 64:
                    try:
                        sub_name = winreg.EnumKey(root, idx)
                    except OSError:
                        break
                    idx += 1
                    if not sub_name.isdecimal():
                        continue
                    try:
                        with winreg.OpenKey(root, sub_name) as sub:
                            match_id = ""
                            try:
                                match_id = str(winreg.QueryValueEx(sub, "MatchingDeviceId")[0])
                            except OSError:
                                pass
                            if "ven_1002" not in match_id.lower():
                                continue

                            def _reg_str(name: str) -> str | None:
                                try:
                                    val = winreg.QueryValueEx(sub, name)[0]
                                    return str(val) if val is not None else None
                                except OSError:
                                    return None

                            ocl_dll = _reg_str("OpenCLDriverName")
                            ocl_ver = _win_file_version(Path(ocl_dll)) if ocl_dll else None
                            entries.append({
                                "platform": "AMD Accelerated Parallel Processing",
                                "vendor": "0x1002",
                                "device": _reg_str("DriverDesc") or "",
                                "matching_device_id": match_id,
                                "driver_version": ocl_ver or _reg_str("DriverVersion") or "",
                                "adapter_driver_version": _reg_str("DriverVersion"),
                                "icd_dll": ocl_dll,
                                "os": "windows",
                                "source": "registry_display_class",
                            })
                    except OSError:
                        continue
        except OSError:
            pass

    for g in getattr(rep, "gpus", ()) or ():
        vendor = str(getattr(g, "vendor", "")).lower()
        name = str(getattr(g, "name", ""))
        if vendor == "0x1002" or "radeon" in name.lower() or re.search(r"\bamd\b", name, re.I):
            entries.append({
                "platform": "AMD Accelerated Parallel Processing",
                "vendor": vendor or "0x1002",
                "device": name,
                "driver_version": "",
                "os": "windows",
                "source": "doctor_report_gpus",
            })
    return entries


def _is_amd_opencl_entry(entry: dict[str, Any]) -> bool:
    text = " ".join(
        str(entry.get(k) or "")
        for k in ("platform", "name", "vendor", "device", "icd_dll", "driver_version", "version")
    ).lower()
    return bool(
        "1002" in text
        or "radeon" in text
        or "amdocl" in text
        or "amd-app" in text
        or "amd accelerated" in text
        or re.search(r"\bamd\b", text)
        or "gfx1" in text
        or entry.get("pal") is True
    )


def _matches_pal_3661_driver(entry: dict[str, Any]) -> bool:
    ver = " ".join(
        str(entry.get(k) or "")
        for k in ("driver_version", "version", "runtime", "platform", "name")
    )
    if AMD_OPENCL_PAL_BUG_DRIVER not in ver:
        return False
    os_hint = str(entry.get("os") or "").strip().lower()
    if os_hint and "win" not in os_hint and "pal" not in ver.lower():
        return False
    return _is_amd_opencl_entry(entry) or ("pal" in ver.lower())


def _check_opencl_pal_canary(
    rep: Any,
    is_windows: bool,
    opencl_pal_probe: Callable[[], dict[str, Any] | list[dict[str, Any]] | None] | None,
) -> dict[str, Any]:
    base_details: dict[str, Any] = {
        "driver_match": AMD_OPENCL_PAL_BUG_DRIVER,
        "canary_subgroup_size": AMD_OPENCL_PAL_CANARY_SUBGROUP_SIZE,
        "expected_canary_sum": AMD_OPENCL_PAL_CANARY_EXPECTED_SUM,
        "broken_half_wave_sum": AMD_OPENCL_PAL_CANARY_BROKEN_SUM,
        "mitigations": {
            "subgroup_reduce": "Avoid cl_khr_subgroups; use pure OpenCL 1.2 wave32 LDS reduction.",
            "command_queue": "Reuse/loan a single cl_command_queue per context (avoids 10.5x 2-queue PAL cliff).",
            "scratch_pool": "Use lazy-grow scratch (avoids ~64.8 MiB PAL fast-pool cliff under high VRAM pressure).",
        },
    }
    if opencl_pal_probe is None:
        if not is_windows:
            return _check(
                "amd_opencl_pal_subgroup_canary",
                "skip",
                "Windows AMD OpenCL PAL 3661.0 canary check skipped on non-Windows OS.",
                "",
                base_details,
            )
        if sys.platform != "win32":
            return _check(
                "amd_opencl_pal_subgroup_canary",
                "skip",
                "Windows OpenCL ICD registry inspection unavailable outside native win32.",
                "",
                base_details,
            )
        entries = _read_windows_amd_opencl_pal_info(rep)
    else:
        raw = opencl_pal_probe()
        if raw is None:
            return _check(
                "amd_opencl_pal_subgroup_canary",
                "skip",
                "AMD OpenCL PAL canary check skipped (empty probe result).",
                "",
                base_details,
            )
        if isinstance(raw, dict) and raw.get("skipped"):
            return _check(
                "amd_opencl_pal_subgroup_canary",
                "skip",
                f"AMD OpenCL PAL canary check skipped ({raw.get('reason') or 'unavailable'}).",
                "",
                {**base_details, **raw},
            )
        if isinstance(raw, list):
            entries = [dict(x) for x in raw if isinstance(x, dict)]
        elif isinstance(raw, dict):
            entries = []
            for key in ("platforms", "drivers", "devices"):
                seq = raw.get(key)
                if isinstance(seq, list):
                    entries.extend(dict(x) for x in seq if isinstance(x, dict))
            if not entries and any(
                k in raw
                for k in (
                    "platform",
                    "name",
                    "vendor",
                    "driver_version",
                    "version",
                    "device",
                    "observed_sum",
                    "canary_sum",
                    "pal",
                )
            ):
                entries = [dict(raw)]
            elif any(k in raw for k in ("observed_sum", "canary_sum")) and entries:
                for item in entries:
                    if "observed_sum" not in item and "canary_sum" not in item:
                        if "observed_sum" in raw:
                            item["observed_sum"] = raw["observed_sum"]
                        if "canary_sum" in raw:
                            item["canary_sum"] = raw["canary_sum"]
                        if "subgroup_size" in raw and "subgroup_size" not in item:
                            item["subgroup_size"] = raw["subgroup_size"]
        else:
            entries = []

    if not entries:
        return _check(
            "amd_opencl_pal_subgroup_canary",
            "skip",
            "No Windows AMD OpenCL PAL platform detected.",
            "",
            {**base_details, "platforms": []},
        )

    matched_3661 = [e for e in entries if _matches_pal_3661_driver(e)]
    canary_failures: list[dict[str, Any]] = []
    canary_passes: list[dict[str, Any]] = []
    for e in entries:
        raw_obs = e["observed_sum"] if "observed_sum" in e else e.get("canary_sum")
        if raw_obs is None:
            continue
        sg_size = int(e.get("subgroup_size") or AMD_OPENCL_PAL_CANARY_SUBGROUP_SIZE)
        expected = float(
            e["expected_sum"]
            if e.get("expected_sum") is not None
            else (sg_size * (sg_size + 1) / 2.0)
        )
        try:
            observed = float(raw_obs)
        except (TypeError, ValueError):
            canary_failures.append({"subgroup_size": sg_size, "observed_sum": raw_obs, "expected_sum": expected})
            continue
        rec = {"subgroup_size": sg_size, "observed_sum": observed, "expected_sum": expected}
        if not math.isfinite(observed) or observed != expected:
            canary_failures.append(rec)
        else:
            canary_passes.append(rec)

    details = {
        **base_details,
        "matched_3661_pal": bool(matched_3661),
        "matched_entries": matched_3661,
        "canary_failures": canary_failures,
        "canary_passes": canary_passes,
        "platforms": entries,
    }

    if matched_3661 or canary_failures:
        reasons: list[str] = []
        if matched_3661:
            vers = sorted({str(e.get("driver_version") or e.get("version") or AMD_OPENCL_PAL_BUG_DRIVER) for e in matched_3661})
            reasons.append(f"detected Windows AMD OpenCL PAL driver {', '.join(vers)}")
        if canary_failures:
            first = canary_failures[0]
            obs_s = first["observed_sum"]
            exp_s = first["expected_sum"]
            obs_disp = int(obs_s) if isinstance(obs_s, float) and obs_s.is_integer() else obs_s
            exp_disp = int(exp_s) if isinstance(exp_s, float) and exp_s.is_integer() else exp_s
            reasons.append(
                f"sub_group_reduce_add(1..{first['subgroup_size']}) canary returned {obs_disp} (expected {exp_disp})"
            )
        return _check(
            "amd_opencl_pal_subgroup_canary",
            "warn",
            (
                f"AMD OpenCL PAL canary warning ({'; '.join(reasons)}): "
                "half-wave sub_group_reduce_add(1..32)==136 vs 528 bug -> avoid cl_khr_subgroups and use pure "
                "OpenCL 1.2 wave32 LDS reduction; 10.5x 2-queue PAL cliff -> reuse/loan a single cl_command_queue "
                "per context; ~64.8 MiB PAL fast-pool cliff under high VRAM pressure -> use lazy-grow scratch."
            ),
            _AMD_OPENCL_PAL_REMEDIATION,
            details,
        )

    amd_entries = [e for e in entries if _is_amd_opencl_entry(e)]
    if amd_entries or canary_passes:
        return _check(
            "amd_opencl_pal_subgroup_canary",
            "pass",
            "AMD OpenCL platform(s) present with no PAL 3661.0 driver match and no subgroup canary failure.",
            "",
            details,
        )

    return _check(
        "amd_opencl_pal_subgroup_canary",
        "skip",
        "No Windows AMD OpenCL PAL platform detected.",
        "",
        details,
    )


def evaluate_doctor_v2_checks(
    rep: Any,
    *,
    environ: dict[str, str] | None = None,
    is_windows: bool | None = None,
    neo_probe: Callable[[], str | None] | None = None,
    driver_probe: Callable[[], dict[str, Any] | list[dict[str, Any]] | None] | None = None,
    ze_loader_probe: Callable[[], dict[str, Any] | None] | None = None,
    whea_probe: Callable[[], dict[str, Any] | None] | None = None,
    aspm_probe: Callable[[], dict[str, Any] | None] | None = None,
    commit_probe: Callable[[], dict[str, int | str | None] | None] | None = None,
    opencl_pal_probe: Callable[[], dict[str, Any] | list[dict[str, Any]] | None] | None = None,
    vram_mb: float | None = None,
    vmm_reserved_va_mb: float = 0.0,
    hpc_budget_mb: float = DEFAULT_HPC_BUDGET_MB,
    disk_usage_fn: Callable[[Path], Any] | None = None,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate all additive Doctor v2 checks without modifying existing DoctorReport fields."""
    env = os.environ if environ is None else environ
    if is_windows is None:
        from . import hardware
        win = bool(hardware.WINDOWS)
    else:
        win = bool(is_windows)
    return [
        _check_glibc_version(rep, win),
        _check_neo_runtime(rep, win, neo_probe),
        _check_win11_b70_driver(rep, win, driver_probe, verbose=verbose),
        _check_ze_loader_conflict(rep, win, ze_loader_probe, env=env, verbose=verbose),
        _check_l0_v2_env(env, win),
        _check_issue_138123_2xbmg_igpu(rep, env, win),
        _check_whea_17(win, whea_probe),
        _check_win11_pcie_aspm_ac(win, aspm_probe),
        _check_neo_cache_dir(env, disk_usage_fn=disk_usage_fn),
        _check_win11_wddm_commit_budget(
            rep,
            win,
            commit_probe,
            vram_mb=vram_mb,
            vmm_reserved_va_mb=vmm_reserved_va_mb,
            hpc_budget_mb=hpc_budget_mb,
        ),
        _check_opencl_pal_canary(rep, win, opencl_pal_probe),
        _check_b65_super_disambiguation(rep),
    ]


def _resolve_model_arch(model_str: str | None) -> str:
    if not model_str:
        return ""
    try:
        from .catalog import resolve_model

        entry = resolve_model(model_str)
        arch = str(getattr(entry, "architecture", "") or "").strip().lower()
        if arch:
            return arch
    except Exception:
        pass
    low = model_str.lower()
    if any(tok in low for tok in ("qwen3.5", "qwen35", "ajax-9b", "ajax9b")):
        return "qwen35"
    return ""


def _normalize_ple_vram_mode(ple_vram: str | None) -> str:
    if ple_vram is None or str(ple_vram).strip() == "":
        return "host"
    norm = _PLE_VRAM_ALIASES.get(str(ple_vram).strip().lower())
    if norm is None:
        raise ValueError(f"Unsupported ple_vram mode {ple_vram!r}; expected one of: host, partial, full")
    return norm


def _is_host_ple_tensor_name(name: str) -> bool:
    low = name.lower()
    if "per_layer_token_embd" in low:
        return True
    # DeepSeek-V4.1 keeps small per-block engram_kv/engram_gate tensors in GPU VRAM;
    # larger Engram lookup tables remain host/NVMe-mapped.
    if "engram" in low and not low.endswith(("engram_kv.weight", "engram_gate.weight")):
        return True
    return False


def _inspect_ple_bytes(entry: Any) -> tuple[int, bool]:
    """Return (ple_bytes, included_in_local_weights) from GGUF headers or catalog files."""
    ple_bytes = 0
    local_path = getattr(entry, "local_path", None)
    if local_path:
        p = Path(local_path)
        if p.is_file() and p.suffix.lower() in (".gguf", ".gguf_file"):
            try:
                from .planner import _gguf_tables, _split_shards

                paths = [s for s in _split_shards(p) if s.is_file()]
                sidecar = getattr(entry, "ple_path", None)
                if sidecar:
                    sp = Path(sidecar)
                    if sp.is_file() and sp.resolve() not in {s.resolve() for s in paths}:
                        paths.append(sp)
                if paths:
                    _, ts = _gguf_tables(paths, frozenset())
                    ple_bytes = sum(
                        int(v[2])
                        for k, v in ts.items()
                        if _is_host_ple_tensor_name(k) and v[2]
                    )
            except Exception:
                ple_bytes = 0
        return max(0, ple_bytes), True
    for fspec in getattr(entry, "files", ()) or ():
        if getattr(fspec, "role", None) == "engram" or getattr(fspec, "is_embedding", False):
            ple_bytes += max(0, int(getattr(fspec, "bytes_size", 0) or 0))
    return max(0, ple_bytes), False


def _estimate_weights_and_kv_mb(
    model: str,
    *,
    slots: int,
    ctx: int,
    kv: str,
    warnings: list[str],
    ple_vram_mode: str = "host",
) -> tuple[float, float, int]:
    """Estimate GPU weights, KV cache, and host-mapped PLE (MiB) from catalog or local metadata."""
    from .catalog import resolve_model

    entry = resolve_model(model)
    weights_bytes = 0
    if entry.local_path:
        weights_bytes = int(getattr(entry, "size_bytes", 0) or 0)
        if not weights_bytes:
            p = Path(entry.local_path)
            if p.is_file():
                weights_bytes = p.stat().st_size
            elif p.is_dir():
                weights_bytes = sum(f.stat().st_size for f in p.glob("*.safetensors") if f.is_file())
    if not weights_bytes:
        for fspec in getattr(entry, "files", ()) or ():
            if fspec.role in ("main", "shard") and not getattr(fspec, "is_embedding", False):
                weights_bytes += max(0, int(getattr(fspec, "bytes_size", 0) or 0))

    ple_bytes, ple_included = _inspect_ple_bytes(entry)
    gpu_frac = _PLE_VRAM_GPU_FRACTION[ple_vram_mode]
    if ple_included:
        eff_ple_bytes = min(ple_bytes, weights_bytes)
        gpu_weights_bytes = (weights_bytes - eff_ple_bytes) + eff_ple_bytes * gpu_frac
        host_ple_bytes = eff_ple_bytes * (1.0 - gpu_frac)
    else:
        gpu_weights_bytes = weights_bytes + ple_bytes * gpu_frac
        host_ple_bytes = ple_bytes * (1.0 - gpu_frac)
    weights_mb = gpu_weights_bytes / (1024.0 * 1024.0)
    host_mapped_ple_mb = int(math.ceil(host_ple_bytes / (1024.0 * 1024.0))) if host_ple_bytes > 0 else 0

    kv_bpe = _KV_BYTES_PER_ELEM[kv]
    kv_mb: float | None = None
    try:
        from .planner import LaunchOptions, estimate_model_info

        info = estimate_model_info(entry, LaunchOptions(ctx=ctx))
        per_rank_gib = info.get("kv_per_rank_gib")
        ranks = max(1, int(info.get("rank_count") or 1))
        if per_rank_gib is not None:
            base_dtype = str(info.get("kv_dtype") or "FP16").lower()
            base_bpe = _KV_BYTES_PER_ELEM.get(base_dtype, 2.0)
            ratio = kv_bpe / base_bpe if base_bpe > 0 else 1.0
            kv_mb = float(per_rank_gib) * ranks * 1024.0 * slots * ratio
    except Exception:
        kv_mb = None
    if kv_mb is None:
        # Conservative fallback: 32 layers x 8 KV heads x 128 head_dim x 2 (K+V) = 65536 elems/token.
        kv_mb = (ctx * slots * 65536 * kv_bpe) / (1024.0 * 1024.0)
        warnings.append("KV cache estimated with conservative 32L/8KVH/128D heuristic.")
    return weights_mb, kv_mb, host_mapped_ple_mb


def _nonneg_float(value: Any, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative finite number") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return num


def _pos_int(value: Any, name: str) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        s = str(value).strip()
        if not s or not s.lstrip("+").isdecimal():
            raise ValueError
        num = int(s)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if num < 1:
        raise ValueError(f"{name} must be >= 1")
    return num


def evaluate_hardware_fit(
    *,
    model: str | None = None,
    model_gb: float | str | None = None,
    vram_mb: float | str | None = None,
    vmm_reserved_va_mb: float | str = 0,
    hpc_budget_mb: float | str = DEFAULT_HPC_BUDGET_MB,
    slots: int | str = 1,
    ctx: int | str = 4096,
    kv: str = "q8_0",
    mode: str | None = None,
    quality: str | None = None,
    ple_vram: str | None = None,
    ple_mb: float | str | None = None,
    gpu_vram_mb: float | None = None,
    commit_status: dict[str, int | str | None] | None = None,
) -> dict[str, Any]:
    """Pure reusable Hardware Fit Checker backing GET /v1/fit."""
    vmm_mb = _nonneg_float(vmm_reserved_va_mb, "vmm_reserved_va_mb")
    hpc_mb = _nonneg_float(hpc_budget_mb, "hpc_budget_mb")
    slots_i = _pos_int(slots, "slots")
    ctx_i = _pos_int(ctx, "ctx")
    kv_norm = str(kv or "q8_0").strip().lower()
    if kv_norm not in _KV_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported kv dtype {kv!r}; expected one of: {', '.join(sorted(_KV_BYTES_PER_ELEM))}")
    raw_mode = mode if mode not in (None, "") else quality
    mode_norm = str(raw_mode).strip().lower() if raw_mode not in (None, "") else None
    if mode_norm is not None and mode_norm not in ("lossless", "balanced", "speed"):
        raise ValueError(f"Unsupported mode/quality {raw_mode!r}; expected one of: lossless, balanced, speed")
    ple_vram_norm = _normalize_ple_vram_mode(ple_vram)
    ple_mb_val = (
        _nonneg_float(ple_mb, "ple_mb")
        if ple_mb is not None and str(ple_mb).strip() != ""
        else None
    )

    warnings: list[str] = []
    remediation: list[str] = []
    model_str = str(model).strip() if model is not None and str(model).strip() else None
    model_arch = _resolve_model_arch(model_str)
    host_mapped_ple_mb = 0

    if vram_mb is not None and str(vram_mb).strip() != "":
        req_vram_mb = int(math.ceil(_nonneg_float(vram_mb, "vram_mb")))
    elif model_gb is not None and str(model_gb).strip() != "":
        total_weights_mb = _nonneg_float(model_gb, "model_gb") * 1024.0
        eff_ple_mb = min(ple_mb_val or 0.0, total_weights_mb)
        gpu_frac = _PLE_VRAM_GPU_FRACTION[ple_vram_norm]
        weights_mb = total_weights_mb - eff_ple_mb * (1.0 - gpu_frac)
        host_mapped_ple_mb = int(math.ceil(eff_ple_mb * (1.0 - gpu_frac))) if eff_ple_mb > 0 and gpu_frac < 1.0 else 0
        kv_mb = (ctx_i * slots_i * 65536 * _KV_BYTES_PER_ELEM[kv_norm]) / (1024.0 * 1024.0)
        req_vram_mb = int(math.ceil(weights_mb + kv_mb + 768.0))
        warnings.append("KV cache estimated from model_gb using conservative 32L/8KVH/128D heuristic.")
    elif model_str:
        weights_mb, kv_mb, host_mapped_ple_mb = _estimate_weights_and_kv_mb(
            model_str, slots=slots_i, ctx=ctx_i, kv=kv_norm, warnings=warnings, ple_vram_mode=ple_vram_norm,
        )
        req_vram_mb = int(math.ceil(weights_mb + kv_mb + 768.0))
    else:
        req_vram_mb = 0

    if host_mapped_ple_mb > 0:
        if ple_vram_norm == "partial":
            warnings.append(
                f"Host-mapped PLE/Engram: {host_mapped_ple_mb} MiB excluded from GPU VRAM "
                "(ple_vram=partial; 50% GPU / 50% host estimate because runtime packs whole PLE heads greedily)."
            )
        else:
            warnings.append(
                f"Host-mapped PLE/Engram: {host_mapped_ple_mb} MiB excluded from GPU VRAM "
                f"(ple_vram={ple_vram_norm}; file-backed mmap in host RAM)."
            )

    if model_arch == "qwen35" and (mode_norm == "balanced" or kv_norm in ("q8_0", "q8")):
        reasons = []
        if mode_norm == "balanced":
            reasons.append("--mode balanced")
        if kv_norm in ("q8_0", "q8"):
            reasons.append("--kv q8_0 (which forces mode=balanced even when --mode lossless is set)")
        warnings.append(
            f"qwen35 {' + '.join(reasons)} triggers the Qwen3.5-9B balanced slowdown: "
            "--mode balanced is 2.33x slower on prefill (f16+balanced 8K=775 vs 1805 tok/s, "
            "32K=753 vs 1687 tok/s), and --kv q8_0 --mode lossless silently forces mode=balanced; "
            "recommend default --mode lossless --kv f16 until upstream fixes balanced."
        )
        remediation.append("Use default --mode lossless --kv f16 on qwen35 (Qwen3.5-9B) until upstream fixes balanced.")

    if slots_i >= 4 and ctx_i >= 8192:
        warnings.append(
            f"Filled long-context multi-slot regime ({slots_i}x{ctx_i}; e.g. 4x8K/4x32K) "
            "may experience multi-slot slowdown until the upstream multi-slot kernel fix lands."
        )

    if gpu_vram_mb is None:
        from .hardware import detect_intel_gpus

        gpus = detect_intel_gpus()
        total_gib = sum(
            float(g.vram_gib)
            for g in gpus
            if not getattr(getattr(g, "profile", None), "shared_memory", False) and (g.vram_gib or 0) > 0
        )
        eff_gpu_vram_mb = int(round(total_gib * 1024))
    else:
        eff_gpu_vram_mb = int(round(_nonneg_float(gpu_vram_mb, "gpu_vram_mb")))

    commit = commit_status if commit_status is not None else read_commit_status_mb()
    commit_limit_mb = int(commit["commit_limit_mb"]) if commit and commit.get("commit_limit_mb") is not None else None
    commit_avail_mb = int(commit["commit_avail_mb"]) if commit and commit.get("commit_avail_mb") is not None else None
    phys_total_mb = int(commit["phys_total_mb"]) if commit and commit.get("phys_total_mb") is not None else None
    pf_sys_managed = commit.get("pagefile_system_managed") if isinstance(commit, dict) else None

    if host_mapped_ple_mb > 0 and phys_total_mb is not None and host_mapped_ple_mb > phys_total_mb:
        warnings.append(
            f"Host-mapped PLE/Engram ({host_mapped_ple_mb} MiB) exceeds physical RAM "
            f"({phys_total_mb} MiB); NVMe paging may slow token lookups."
        )

    required_commit_mb = compute_win11_commit_budget_mb(req_vram_mb, vmm_mb, hpc_mb)

    fit = "ok"
    if eff_gpu_vram_mb > 0 and req_vram_mb > eff_gpu_vram_mb:
        fit = "no_fit"
        deficit = req_vram_mb - eff_gpu_vram_mb
        warnings.append(
            f"Required VRAM {req_vram_mb} MiB exceeds detected GPU VRAM {eff_gpu_vram_mb} MiB by {deficit} MiB."
        )
        remediation.append("Use a smaller quantization, reduce --ctx/--slots, switch --kv q8_0/fp4, or add another GPU.")
    elif eff_gpu_vram_mb > 0 and req_vram_mb > int(eff_gpu_vram_mb * 0.90):
        if fit == "ok":
            fit = "warn"
        warnings.append(
            f"Tight VRAM headroom: {req_vram_mb} MiB required of {eff_gpu_vram_mb} MiB detected (>90%)."
        )
        remediation.append("Reduce --ctx or --slots if runtime allocations hit OOM.")
    elif eff_gpu_vram_mb == 0 and req_vram_mb > 0:
        if fit == "ok":
            fit = "warn"
        warnings.append("No discrete GPU VRAM detected to verify against required_vram_mb.")

    if commit_limit_mb is not None and required_commit_mb > commit_limit_mb:
        deficit = required_commit_mb - commit_limit_mb
        if pf_sys_managed is True:
            if fit == "ok":
                fit = "warn"
            warnings.append(
                f"Required OS commit {required_commit_mb} MiB exceeds current commit limit "
                f"{commit_limit_mb} MiB by {deficit} MiB; Windows system-managed pagefile can "
                "auto-grow to cover it if free system-drive space is available."
            )
            remediation.append(
                _pagefile_remediation_mb(required_commit_mb, phys_total_mb, deficit)
                + " (Windows system-managed pagefile will typically auto-grow on demand.)"
            )
        else:
            fit = "no_fit"
            warnings.append(
                f"Required OS commit {required_commit_mb} MiB exceeds commit limit {commit_limit_mb} MiB by {deficit} MiB."
            )
            remediation.append(_pagefile_remediation_mb(required_commit_mb, phys_total_mb, deficit))
    elif commit_avail_mb is not None and required_commit_mb > commit_avail_mb:
        if fit == "ok":
            fit = "warn"
        deficit = required_commit_mb - commit_avail_mb
        warnings.append(
            f"Required OS commit {required_commit_mb} MiB exceeds currently available commit {commit_avail_mb} MiB by {deficit} MiB."
        )
        remediation.append(
            _pagefile_remediation_mb(required_commit_mb, phys_total_mb, deficit)
            + " Or close memory-heavy apps before loading."
        )

    return {
        "object": "hardware_fit",
        "fit": fit,
        "gpu_vram_mb": eff_gpu_vram_mb,
        "required_vram_mb": req_vram_mb,
        "vmm_reserved_va_mb": int(math.ceil(vmm_mb)),
        "hpc_budget_mb": int(math.ceil(hpc_mb)),
        "required_commit_mb": required_commit_mb,
        "commit_limit_mb": commit_limit_mb,
        "commit_avail_mb": commit_avail_mb,
        "pagefile_system_managed": pf_sys_managed,
        "formula": DELL_T2_COMMIT_FORMULA,
        "slots": slots_i,
        "ctx": ctx_i,
        "kv": kv_norm,
        "mode": mode_norm,
        "ple_vram_mode": ple_vram_norm,
        "host_mapped_ple_mb": host_mapped_ple_mb,
        "model": model_str,
        "warnings": warnings,
        "remediation": remediation,
    }
