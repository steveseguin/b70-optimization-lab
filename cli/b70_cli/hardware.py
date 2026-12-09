"""Hardware, Intel SYCL/Level Zero runtime, card lock, and tool discovery."""
from __future__ import annotations

import fcntl
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


B70_PCI_VENDOR = "0x8086"
B70_PCI_DEVICE = "0xe223"  # Intel Arc Pro B70 32 GiB (Battlemage BMG-G31)

UNIFIED_ENGINE_DIR_PATTERNS = ("arcane-v*-universal-*", "b70-runtime-*")

ONEAPI_LIB_CANDIDATES = (
    "/opt/intel/oneapi/compiler/latest/lib",
    "/opt/intel/oneapi/compiler/2026.1/lib",
    "/opt/intel/oneapi/umf/latest/lib",
    "/opt/intel/oneapi/tbb/latest/lib",
)


@dataclass
class GpuInfo:
    index: int
    pci_slot: str
    vendor: str
    device: str
    name: str
    is_b70: bool
    vram_gib: float
    busy: bool = False
    owner: str = ""


@dataclass
class DoctorReport:
    os_name: str
    glibc_version: str
    glibc_ok: bool
    gpus: list[GpuInfo] = field(default_factory=list)
    b70_count: int = 0
    free_b70_cards: list[int] = field(default_factory=list)
    sycl_lib_path: str | None = None
    sycl_ok: bool = False
    ram_total_gib: float = 0.0
    ram_avail_gib: float = 0.0
    disk_free_gib: float = 0.0
    server_python: str | None = None
    llama_server: str | None = None
    ctxkeeper_path: str | None = None
    warnings: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)


def get_b70_home() -> Path:
    return Path(os.environ.get("B70_HOME") or (Path.home() / ".local" / "share" / "b70"))


def get_locks_dir() -> Path:
    if os.environ.get("INK_LOCKS"):
        return Path(os.environ["INK_LOCKS"])
    lab_locks = Path("/home/steve/inkling-work/locks")
    if lab_locks.is_dir() and os.access(lab_locks, os.W_OK):
        return lab_locks
    return get_b70_home() / "locks"


def parse_glibc_version() -> tuple[str, bool]:
    try:
        raw = os.confstr("CS_GNU_LIBC_VERSION") or ""
        parts = raw.split()
        ver = parts[-1] if parts else "unknown"
        nums = tuple(int(x) for x in ver.split(".")[:2])
        return ver, nums >= (2, 39)
    except Exception:
        return "unknown", False


def read_mem_gib() -> tuple[float, float]:
    total_kb = avail_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except OSError:
        pass
    return round(total_kb / (1024 * 1024), 1), round(avail_kb / (1024 * 1024), 1)


def find_sycl_lib_dirs() -> list[str]:
    dirs: list[str] = []
    for d in ONEAPI_LIB_CANDIDATES:
        p = Path(d)
        if p.is_dir():
            real = str(p.resolve())
            if real not in dirs and str(p) not in dirs:
                dirs.append(str(p))
    return dirs


def find_sycl_runtime() -> str | None:
    # Check self-contained Arcane and b70-runtime bundles first, then legacy dirs.
    engines_root = get_b70_home() / "engines"
    if engines_root.is_dir():
        for pat in (*UNIFIED_ENGINE_DIR_PATTERNS, "inkling2-*", "b70-universal-*"):
            for cand in sorted(engines_root.glob(f"{pat}/lib/libsycl.so.9"), reverse=True):
                if cand.exists():
                    return str(cand)
    for d in ONEAPI_LIB_CANDIDATES:
        cand = Path(d) / "libsycl.so.9"
        if cand.exists():
            return str(cand)
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "libsycl.so.9" in line and "=>" in line:
                return line.split("=>", 1)[1].strip()
    except Exception:
        pass
    return None


def _read_int_file(p: Path) -> int | None:
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def read_gpu_telemetry(pci_slot: str) -> dict[str, Any]:
    """Read live sysfs temperature, energy (µJ), power cap, and GT frequency for an Intel GPU."""
    dev = Path("/sys/bus/pci/devices") / pci_slot
    out: dict[str, Any] = {
        "pkg_temp_c": None,
        "vram_temp_c": None,
        "energy_uj": None,
        "power_cap_w": None,
        "act_freq_mhz": None,
        "max_freq_mhz": None,
    }
    if not dev.is_dir():
        return out

    hwmon_root = dev / "hwmon"
    if hwmon_root.is_dir():
        for hm in sorted(hwmon_root.iterdir()):
            if not hm.is_dir():
                continue
            for lbl_file in hm.glob("temp*_label"):
                try:
                    lbl = lbl_file.read_text(encoding="utf-8").strip().lower()
                except OSError:
                    continue
                inp = lbl_file.with_name(lbl_file.name.replace("_label", "_input"))
                val = _read_int_file(inp)
                if val is None:
                    continue
                if lbl == "pkg" and out["pkg_temp_c"] is None:
                    out["pkg_temp_c"] = round(val / 1000.0, 1)
                elif lbl == "vram" and out["vram_temp_c"] is None:
                    out["vram_temp_c"] = round(val / 1000.0, 1)
            if out["energy_uj"] is None:
                out["energy_uj"] = _read_int_file(hm / "energy1_input")
            if out["power_cap_w"] is None:
                pcap = _read_int_file(hm / "power1_cap")
                if pcap is not None:
                    out["power_cap_w"] = round(pcap / 1_000_000.0, 1)

    freq_dir = dev / "tile0" / "gt0" / "freq0"
    if freq_dir.is_dir():
        out["act_freq_mhz"] = _read_int_file(freq_dir / "act_freq")
        out["max_freq_mhz"] = _read_int_file(freq_dir / "max_freq")
    return out


def sample_gpus_with_telemetry(
    prev_energy: dict[str, tuple[float, int]] | None = None,
    now: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[float, int]]]:
    """Detect Intel GPUs + live sysfs telemetry and compute live power (W) from energy delta."""
    import time as _time

    t = _time.monotonic() if now is None else now
    gpus = detect_intel_gpus()
    next_energy: dict[str, tuple[float, int]] = {}
    rows: list[dict[str, Any]] = []
    for g in gpus:
        tel = read_gpu_telemetry(g.pci_slot)
        power_w: float | None = None
        e_uj = tel.get("energy_uj")
        if e_uj is not None:
            next_energy[g.pci_slot] = (t, e_uj)
            if prev_energy and g.pci_slot in prev_energy:
                prev_t, prev_e = prev_energy[g.pci_slot]
                dt = t - prev_t
                if dt > 0.05 and e_uj >= prev_e:
                    power_w = round((e_uj - prev_e) / (dt * 1_000_000.0), 1)
        rows.append({
            "index": g.index,
            "pci_slot": g.pci_slot,
            "name": g.name,
            "is_b70": g.is_b70,
            "vram_gib": g.vram_gib,
            "busy": g.busy,
            "owner": g.owner,
            "pkg_temp_c": tel["pkg_temp_c"],
            "vram_temp_c": tel["vram_temp_c"],
            "power_w": power_w,
            "power_cap_w": tel["power_cap_w"],
            "act_freq_mhz": tel["act_freq_mhz"],
            "max_freq_mhz": tel["max_freq_mhz"],
        })
    return rows, next_energy


def _is_card_locked(locks_dir: Path, card: int) -> tuple[bool, str]:
    lock_file = locks_dir / f"card{card}.lock"
    owner_file = locks_dir / f"card{card}.owner"
    if not lock_file.exists():
        return False, ""
    try:
        fd = os.open(str(lock_file), os.O_RDONLY)
    except OSError:
        return False, ""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False, ""
    except BlockingIOError:
        owner = ""
        try:
            owner = owner_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass
        return True, owner
    finally:
        os.close(fd)


def detect_intel_gpus(locks_dir: Path | None = None) -> list[GpuInfo]:
    """Detect Intel discrete GPUs (prioritizing Arc Pro B70 / PCI 8086:e223)."""
    locks = locks_dir or get_locks_dir()
    pci_root = Path("/sys/bus/pci/devices")
    found: list[tuple[str, str, str]] = []
    if pci_root.is_dir():
        for dev in sorted(pci_root.iterdir()):
            try:
                vendor = (dev / "vendor").read_text().strip().lower()
                device = (dev / "device").read_text().strip().lower()
                cls = (dev / "class").read_text().strip().lower()
            except OSError:
                continue
            # Display controller classes: 0x03xxxx
            if vendor == B70_PCI_VENDOR and cls.startswith("0x03"):
                found.append((dev.name, vendor, device))

    gpus: list[GpuInfo] = []
    for idx, (slot, vendor, device) in enumerate(found):
        is_b70 = device == B70_PCI_DEVICE
        name = "Intel Arc Pro B70 32 GiB (BMG-G31)" if is_b70 else f"Intel GPU ({vendor}:{device})"
        vram_gib = 32.0 if is_b70 else 16.0
        busy, owner = _is_card_locked(locks, idx)
        gpus.append(
            GpuInfo(
                index=idx,
                pci_slot=slot,
                vendor=vendor,
                device=device,
                name=name,
                is_b70=is_b70,
                vram_gib=vram_gib,
                busy=busy,
                owner=owner,
            )
        )
    return gpus


def find_server_python() -> str | None:
    """Find a Python interpreter with aiohttp + jinja2 installed (for the pre-M9 inkling2 server.py only)."""
    cands: list[str] = []
    if os.environ.get("B70_SERVER_PYTHON"):
        cands.append(os.environ["B70_SERVER_PYTHON"])
    cands.extend([
        str(get_b70_home() / "venv" / "bin" / "python3"),
        "/home/steve/dsv41-serve/venv/bin/python3",
        shutil.which("python3") or "python3",
    ])
    seen = set()
    for c in cands:
        if not c or c in seen:
            continue
        seen.add(c)
        if not Path(c).exists() and not shutil.which(c):
            continue
        try:
            rc = subprocess.run(
                [c, "-c", "import aiohttp, jinja2"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).returncode
            if rc == 0:
                return c
        except Exception:
            continue
    return None


def find_llama_server() -> str | None:
    """Locate Tier-2 universal fallback llama-server binary (native or SYCL wrapper)."""
    cands: list[str] = []
    if os.environ.get("B70_LLAMA_SERVER"):
        cands.append(os.environ["B70_LLAMA_SERVER"])
    which_ls = shutil.which("llama-server")
    if which_ls:
        cands.append(which_ls)
    engines_dir = get_b70_home() / "engines"
    if engines_dir.is_dir():
        for p in sorted(engines_dir.glob("llama-*/**/llama-server"), reverse=True):
            cands.append(str(p))
    # Known local lab installations (prefer native binary for fast universal fallback, then container wrapper)
    for pattern in (
        "/home/steve/inkling-work/ref-src/llama.cpp*/build/bin/llama-server",
        "/home/steve/llm-models/gemma4-record-container-*/bin/llama-server",
    ):
        for p in sorted(Path("/").glob(pattern.lstrip("/")), reverse=True):
            cands.append(str(p))
    for c in cands:
        p = Path(c)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def find_ctxkeeper(repo_root: Path | None = None) -> str | None:
    """Locate opt-in ctxkeeper proxy script or executable."""
    if os.environ.get("B70_CTXKEEPER"):
        p = Path(os.environ["B70_CTXKEEPER"])
        if p.is_file():
            return str(p)
    which_ck = shutil.which("ctxkeeper")
    if which_ck:
        return which_ck
    search = []
    if repo_root:
        search.append(repo_root / "tools" / "ctxkeeper" / "ctxkeeper.py")
    search.extend([
        Path(__file__).resolve().parents[2] / "tools" / "ctxkeeper" / "ctxkeeper.py",
        get_b70_home() / "tools" / "ctxkeeper" / "ctxkeeper.py",
        Path("/home/steve/b70-optimization-lab/tools/ctxkeeper/ctxkeeper.py"),
    ])
    for p in search:
        if p.is_file():
            return str(p)
    return None


def build_sycl_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    lib_dirs = find_sycl_lib_dirs()
    existing = env.get("LD_LIBRARY_PATH", "")
    parts = [d for d in lib_dirs if d not in existing.split(":")]
    if parts:
        env["LD_LIBRARY_PATH"] = ":".join(parts + ([existing] if existing else []))
    env.setdefault("ZES_ENABLE_SYSMAN", "1")
    return env


def run_doctor(repo_root: Path | None = None) -> DoctorReport:
    glibc_ver, glibc_ok = parse_glibc_version()
    gpus = detect_intel_gpus()
    b70s = [g for g in gpus if g.is_b70]
    free_b70 = [g.index for g in b70s if not g.busy]
    sycl = find_sycl_runtime()
    ram_total, ram_avail = read_mem_gib()
    disk_path = get_b70_home()
    disk_path.mkdir(parents=True, exist_ok=True)
    disk_free = round(shutil.disk_usage(disk_path).free / (1024**3), 1)
    srv_py = find_server_python()
    llama_srv = find_llama_server()
    ctxk = find_ctxkeeper(repo_root)

    warnings: list[str] = []
    fixes: list[str] = []
    if not glibc_ok:
        warnings.append(f"glibc {glibc_ver} < 2.39 (prebuilt bmg_g31 release targets Ubuntu 24.04+)")
    if not b70s:
        warnings.append("No Intel Arc Pro B70 (PCI 8086:e223) detected")
        fixes.append("Ensure Intel Xe/i915 + Level Zero GPU drivers are installed and user is in 'render'/'video' groups.")
    if sycl is None and any(
        p.is_dir()
        for pat in UNIFIED_ENGINE_DIR_PATTERNS
        for p in (disk_path / "engines").glob(pat)
    ):
        warnings.append("A B70 runtime directory exists, but libsycl.so.9 was not found")
        fixes.append("Reinstall the bundled runtime: b70 pull --engine-only --force")
    if not srv_py:
        warnings.append("No Python interpreter with aiohttp + jinja2 found for inkling2 OpenAI server")
        fixes.append(
            f"Create server venv: python3 -m venv {get_b70_home() / 'venv'} && "
            f"{get_b70_home() / 'venv/bin/pip'} install aiohttp jinja2 pillow"
        )
    if disk_free < 20.0:
        warnings.append(f"Low free disk space ({disk_free:.1f} GiB free in {disk_path})")

    return DoctorReport(
        os_name=f"{platform.system()} {platform.release()} ({platform.machine()})",
        glibc_version=glibc_ver,
        glibc_ok=glibc_ok,
        gpus=gpus,
        b70_count=len(b70s),
        free_b70_cards=free_b70,
        sycl_lib_path=sycl,
        sycl_ok=sycl is not None,
        ram_total_gib=ram_total,
        ram_avail_gib=ram_avail,
        disk_free_gib=disk_free,
        server_python=srv_py,
        llama_server=llama_srv,
        ctxkeeper_path=ctxk,
        warnings=warnings,
        fixes=fixes,
    )


def report_to_dict(rep: DoctorReport) -> dict[str, Any]:
    return {
        "os": rep.os_name,
        "glibc": {"version": rep.glibc_version, "ok": rep.glibc_ok},
        "gpus": [
            {
                "index": g.index,
                "pci_slot": g.pci_slot,
                "name": g.name,
                "is_b70": g.is_b70,
                "vram_gib": g.vram_gib,
                "busy": g.busy,
                "owner": g.owner,
            }
            for g in rep.gpus
        ],
        "b70_count": rep.b70_count,
        "free_b70_cards": rep.free_b70_cards,
        "sycl_runtime": {"ok": rep.sycl_ok, "path": rep.sycl_lib_path},
        "ram_gib": {"total": rep.ram_total_gib, "available": rep.ram_avail_gib},
        "disk_free_gib": rep.disk_free_gib,
        "server_python": rep.server_python,
        "llama_server": rep.llama_server,
        "ctxkeeper": rep.ctxkeeper_path,
        "warnings": rep.warnings,
        "fixes": rep.fixes,
    }
