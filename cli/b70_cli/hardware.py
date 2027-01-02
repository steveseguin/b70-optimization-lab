"""Hardware, Intel SYCL/Level Zero runtime, card lock, and tool discovery."""
from __future__ import annotations

import errno
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gpu_profiles import GPU_PROFILES, SUPPORTED_ARC_KEYS, UNKNOWN, GpuProfile, match_gpu


WINDOWS = sys.platform == "win32"
PATH_SEPARATOR = ";" if WINDOWS else os.pathsep
if WINDOWS:
    try:
        import msvcrt
    except ImportError:  # Non-CPython runtimes and platform mocks.
        msvcrt = None
        _local_lock = threading.RLock()
else:
    import fcntl


@contextmanager
def exclusive_lock(fd: int, *, blocking: bool = True):
    """Use byte zero even for an empty lock file or an append-mode descriptor."""
    if not WINDOWS:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
        return
    if msvcrt is None:
        # No OS lock available. Serialize threads and never certify a card as free.
        if not blocking:
            raise BlockingIOError("card lock state unavailable")
        with _local_lock:
            yield
        return
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            break
        except OSError as exc:
            if not blocking or exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            time.sleep(0.1)
    try:
        yield
    finally:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def executable(path: Path) -> Path:
    if not WINDOWS:
        return path
    # The internal target name also identifies older bundles with no arcane.exe.
    if path.name == "b70_engine" and (arcane := path.with_name("arcane.exe")).is_file():
        return arcane
    return path.with_name(path.name + ".exe")


def process_group_options() -> dict[str, int | bool]:
    if WINDOWS:
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)}
    return {"start_new_session": True}


B70_PCI_VENDOR = "0x8086"
B70_PCI_DEVICE = f"0x{GPU_PROFILES['b70'].pci_ids[0]:04x}"
B70_VRAM_GIB = GPU_PROFILES["b70"].assumed_vram_gib
PCI_DEVICES = Path("/sys/bus/pci/devices")

UNIFIED_ENGINE_DIR_PATTERNS = ("arcane-v*-universal-*", "b70-runtime-*")
_ENGINE_VER_RE = re.compile(r"v(\d+)\.(\d+)(?:\.(\d+))?(?=[^0-9]|$)")


def engine_dir_sort_key(path: Path) -> tuple[tuple[int, int, int], str]:
    """Sort engine directories numerically by vMAJOR.MINOR[.PATCH] so v2.11 > v2.10 > v2.9."""
    m = _ENGINE_VER_RE.search(path.name)
    ver = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else (0, 0, 0)
    return (ver, path.name)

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
    bar_aperture_bytes: int | None = None

    @property
    def profile(self) -> GpuProfile:
        return match_gpu(self.device, self.name, vendor=self.vendor)

    @property
    def is_supported_arc(self) -> bool:
        """Supported Intel Arc B-series card (B70, B60, B50, B580, B570)."""
        return bool(self.is_b70 or self.profile.key in SUPPORTED_ARC_KEYS)

    @property
    def is_arc_b_series(self) -> bool:
        return self.is_supported_arc

    def safe_vram_gib(self, available_ram_gib: float) -> float:
        profile = self.profile
        return profile.safe_vram_gib(
            vram_gib=None if profile.shared_memory and not self.vram_gib else self.vram_gib,
            available_ram_gib=available_ram_gib,
        )

    def hard_vram_gib(self, available_ram_gib: float) -> float:
        profile = self.profile
        return profile.hard_vram_gib(
            vram_gib=None if profile.shared_memory and not self.vram_gib else self.vram_gib,
            available_ram_gib=available_ram_gib,
        )

    @property
    def full_bar(self) -> bool | None:
        # Shared, unknown and size-ambiguous boards have no reliable BAR comparison.
        if self.bar_aperture_bytes is None or not self.vram_gib or self.profile.key == "a770":
            return None
        return self.bar_aperture_bytes >= self.vram_gib * 1024**3


@dataclass
class DoctorReport:
    os_name: str
    glibc_version: str
    glibc_ok: bool | None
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
    swap_total_gib: float | None = None
    swap_free_gib: float | None = None
    ze_loader: str | None = None
    ze_intel_gpu: str | None = None
    neo_version: str | None = None
    ffmpeg: str | None = None
    ffprobe: str | None = None
    asr_helper: dict[str, Any] | None = None
    tts_helper: dict[str, Any] | None = None
    supported_arc_count: int = 0
    free_supported_arc_cards: list[int] = field(default_factory=list)
    selected_engine_root: str | None = None
    selected_bundle_sycl_path: str | None = None
    host_sycl_path: str | None = None
    sycl_provenance: str = "missing"
    selected_engine_error: str | None = None


def get_b70_home() -> Path:
    if os.environ.get("B70_HOME"):
        return Path(os.environ["B70_HOME"])
    if WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "b70"
    return Path.home() / ".local" / "share" / "b70"


def get_locks_dir() -> Path:
    if os.environ.get("INK_LOCKS"):
        return Path(os.environ["INK_LOCKS"])
    if WINDOWS:
        return get_b70_home() / "locks"
    lab_locks = Path("/home/steve/inkling-work/locks")
    if lab_locks.is_dir() and os.access(lab_locks, os.W_OK):
        return lab_locks
    return get_b70_home() / "locks"


def parse_glibc_version() -> tuple[str, bool | None]:
    if WINDOWS:
        return "n/a", None
    try:
        raw = os.confstr("CS_GNU_LIBC_VERSION") or ""
        parts = raw.split()
        ver = parts[-1] if parts else "unknown"
        nums = tuple(int(x) for x in ver.split(".")[:2])
        return ver, nums >= (2, 39)
    except Exception:
        return "unknown", False


def _read_meminfo_gib() -> dict[str, float]:
    if WINDOWS:
        import ctypes

        # MEMORYSTATUSEX has two DWORDs followed by seven DWORDLONGs.
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                        ("remaining", ctypes.c_uint64 * 5)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        try:
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return {}
        except (AttributeError, OSError):
            return {}
        total_phys = int(status.total)
        avail_phys = int(status.available)
        total_pf = int(status.remaining[0])
        avail_pf = int(status.remaining[1])
        out = {
            "MemTotal": round(total_phys / 1024**3, 1),
            "MemAvailable": round(avail_phys / 1024**3, 1),
        }
        # Only derive pagefile/swap values when ullTotalPageFile was actually populated (>= ullTotalPhys).
        if total_phys > 0 and total_pf >= total_phys:
            swap_total = total_pf - total_phys
            out["SwapTotal"] = round(swap_total / 1024**3, 1)
            swap_free = max(0, min(swap_total, avail_pf - avail_phys))
            out["SwapFree"] = round(swap_free / 1024**3, 1)
        return out
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                parts = rest.split()
                if parts and parts[0].isdecimal():
                    values[key] = round(int(parts[0]) / 1024**2, 1)
    except (OSError, UnicodeError):
        pass
    return values


def read_mem_gib(meminfo: dict[str, float] | None = None) -> tuple[float, float]:
    if meminfo is None:
        meminfo = _read_meminfo_gib()
    return meminfo.get("MemTotal", 0.0), meminfo.get("MemAvailable", 0.0)


def read_bar_aperture_bytes(pci_slot: str) -> int | None:
    """Stat the PCI resources once. Never open MMIO or sample fdinfo/hwmon (drm/xe #9462)."""
    if WINDOWS:
        return None
    largest = 0
    for name in ("resource0", "resource2"):
        try:
            largest = max(largest, (PCI_DEVICES / pci_slot / name).stat().st_size)
        except OSError:
            continue
    return largest or None


def find_sycl_lib_dirs() -> list[str]:
    if WINDOWS:
        return []  # The oneAPI command prompt puts DLLs on PATH.
    dirs: list[str] = []
    for d in ONEAPI_LIB_CANDIDATES:
        p = Path(d)
        if p.is_dir():
            real = str(p.resolve())
            if real not in dirs and str(p) not in dirs:
                dirs.append(str(p))
    return dirs


def _ldconfig_libraries() -> dict[str, str]:
    """Inspect the loader cache without loading a driver or enumerating devices."""
    libs = {}
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL, timeout=3)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return libs
    for line in out.splitlines():
        name, _, path = line.partition("=>")
        if name.strip() and path.strip():
            libs.setdefault(name.split()[0], path.strip())
    return libs


def _windows_dll(*names: str) -> str | None:
    for entry in os.environ.get("PATH", "").split(PATH_SEPARATOR):
        if entry:
            for name in names:
                path = Path(entry.strip('"')) / name
                if path.is_file():
                    return str(path)
    return None


def _windows_registry_intel_adapters() -> list[dict[str, Any]]:
    """Read Intel display adapters from HKLM display class registry without spawning subprocesses."""
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []
    reg_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    adapters: list[dict[str, Any]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, reg_key) as root:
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
                        try:
                            match_id = str(winreg.QueryValueEx(sub, "MatchingDeviceId")[0])
                        except OSError:
                            continue
                        if "ven_8086" not in match_id.lower():
                            continue
                        def _reg_val(vname: str) -> Any:
                            try:
                                return winreg.QueryValueEx(sub, vname)[0]
                            except OSError:
                                return None
                        adapters.append({
                            "subkey": sub_name,
                            "matching_device_id": match_id,
                            "desc": str(_reg_val("DriverDesc") or ""),
                            "version": _reg_val("DriverVersion"),
                            "opencl_driver": _reg_val("OpenCLDriverName"),
                            "level_zero_driver": _reg_val("LevelZeroDriverName"),
                            "vulkan_driver": _reg_val("VulkanDriverName"),
                            "user_mode_driver": _reg_val("UserModeDriverName"),
                        })
                except OSError:
                    continue
    except OSError:
        return []
    return adapters


def _windows_ze_intel_gpu() -> str | None:
    """Locate Intel Level Zero ICD DLL on PATH, System32, or the DCH DriverStore directory from winreg."""
    hit = _windows_dll("ze_intel_gpu64.dll", "ze_intel_gpu.dll")
    if hit:
        return hit
    sys32 = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32"
    for name in ("ze_intel_gpu64.dll", "ze_intel_gpu.dll"):
        cand = sys32 / name
        if cand.is_file():
            return str(cand)
    adapters = _windows_registry_intel_adapters()
    # Prefer discrete B70 adapter entries before iGPU entries.
    adapters.sort(key=lambda a: 0 if ("e223" in a["matching_device_id"].lower() or "b70" in a["desc"].lower()) else 1)
    seen_dirs: set[Path] = set()
    for ad in adapters:
        raw_paths: list[str] = []
        for field_name in ("level_zero_driver", "opencl_driver", "vulkan_driver", "user_mode_driver"):
            val = ad.get(field_name)
            if isinstance(val, str) and val:
                raw_paths.append(val)
            elif isinstance(val, (list, tuple)):
                raw_paths.extend(str(x) for x in val if x)
        for rp in raw_paths:
            p = Path(rp)
            if p.name.lower() in ("ze_intel_gpu64.dll", "ze_intel_gpu.dll") and p.is_file():
                return str(p)
            parent = p.parent
            if parent in seen_dirs or not parent.is_dir():
                continue
            seen_dirs.add(parent)
            for name in ("ze_intel_gpu64.dll", "ze_intel_gpu.dll"):
                cand = parent / name
                if cand.is_file():
                    return str(cand)
    return None


def universal_engine_binary(root: Path) -> Path:
    """Shared native universal-engine binary resolver used by launch, pull, doctor, and daemon (#812)."""
    override = os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
    if override:
        return Path(os.path.abspath(os.path.expanduser(override)))
    for folder in ("bin", "build"):
        for name in ("b70_engine", "arcane"):
            binary = executable(root / folder / name)
            if binary.is_file():
                return binary
    return executable(root / "bin" / "b70_engine")


def _is_complete_universal_bundle(root: Path) -> bool:
    """Return True only when `root` has both a supported native engine binary layout and serve/universal_server.py (#812)."""
    return universal_engine_binary(root).is_file() and (root / "serve" / "universal_server.py").is_file()


def resolve_selected_universal_engine_root(*, strict: bool = False) -> tuple[Path | None, str | None]:
    """Single source-of-truth selected-engine root resolver shared by downloader, doctor, and daemon (#812).

    When `B70_UNIVERSAL_ENGINE_BIN` is set to a missing file or lacks `serve/universal_server.py`:
    - `strict=True` raises `FileNotFoundError` (launch path).
    - `strict=False` returns `(None, error_message)` so passive diagnostics report an explicit invalid
      selection instead of falling back to unrelated managed bundles.
    """
    override = os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
    if override:
        binary = Path(os.path.abspath(os.path.expanduser(override)))
        if not binary.is_file():
            err = f"Arcane --engine binary not found: {binary}"
            if strict:
                raise FileNotFoundError(err)
            return None, err
        resolved = binary.resolve()
        candidate_roots: list[Path] = []
        for cand in (
            binary.parent.parent,
            binary.parent.parent.parent,
            resolved.parent.parent,
            resolved.parent.parent.parent,
            Path(__file__).resolve().parents[2] / "arcane",
        ):
            if cand not in candidate_roots:
                candidate_roots.append(cand)
        for root in candidate_roots:
            if (root / "serve" / "universal_server.py").is_file():
                return root, None
        err = f"No serve/universal_server.py for {binary}. Select a complete Arcane bundle."
        if strict:
            raise FileNotFoundError(err)
        return None, err

    cands: list[Path] = []
    if os.environ.get("B70_UNIVERSAL_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_UNIVERSAL_ENGINE_DIR"]))
    if os.environ.get("B70_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_ENGINE_DIR"]))
    engines_root = get_b70_home() / "engines"
    if engines_root.is_dir():
        for pattern in UNIFIED_ENGINE_DIR_PATTERNS:
            cands.extend(sorted(engines_root.glob(pattern), key=engine_dir_sort_key, reverse=True))
        cands.extend(sorted(engines_root.glob("b70-universal-*"), key=engine_dir_sort_key, reverse=True))
    # Support portable Windows/Linux bundle layout where cli/b70_cli/ lives alongside bin/ and serve/.
    self_bundle_root = Path(__file__).resolve().parents[2]
    if self_bundle_root not in cands:
        cands.append(self_bundle_root)
    for d in cands:
        if _is_complete_universal_bundle(d):
            return d, None
    # Only discover complete PATH bundles for b70_engine (keep upstream PATH policy unchanged).
    if binary := shutil.which("b70_engine"):
        root = Path(binary).absolute().parent.parent
        if (root / "serve" / "universal_server.py").is_file() and universal_engine_binary(root) == Path(binary).absolute():
            return root, None
    return None, None


def find_selected_engine_root() -> Path | None:
    """Backward-compatible wrapper returning only the selected bundle root (or None)."""
    root, _ = resolve_selected_universal_engine_root(strict=False)
    return root


def find_bundle_sycl_runtime(bundle_root: Path | None) -> str | None:
    """Locate the SYCL runtime shipped specifically inside `bundle_root` (never unrelated bundles, #812)."""
    if bundle_root is None:
        return None
    if WINDOWS:
        for subdir in ("bin", "lib"):
            for name in ("sycl9.dll", "sycl8.dll", "sycl.dll"):
                cand = bundle_root / subdir / name
                if cand.is_file():
                    return str(cand)
        return None
    cand = bundle_root / "lib" / "libsycl.so.9"
    return str(cand) if cand.is_file() else None


def find_host_sycl_runtime(libs: dict[str, str] | None = None) -> str | None:
    """Locate an ambient host SYCL runtime (PATH on Windows, oneAPI/ldconfig on POSIX, #812)."""
    if WINDOWS:
        return _windows_dll("sycl9.dll", "sycl8.dll", "sycl.dll")
    for d in ONEAPI_LIB_CANDIDATES:
        cand = Path(d) / "libsycl.so.9"
        if cand.is_file():
            return str(cand)
    return (libs if libs is not None else _ldconfig_libraries()).get("libsycl.so.9")


def find_unselected_managed_sycl_runtime() -> str | None:
    """Informational fallback when no complete engine bundle is selected and no host SYCL exists."""
    if WINDOWS:
        return None
    engines_root = get_b70_home() / "engines"
    if engines_root.is_dir():
        for pat in (*UNIFIED_ENGINE_DIR_PATTERNS, "inkling2-*", "b70-universal-*"):
            for cand in sorted(
                engines_root.glob(f"{pat}/lib/libsycl.so.9"),
                key=lambda p: engine_dir_sort_key(p.parent.parent),
                reverse=True,
            ):
                if cand.is_file():
                    return str(cand)
    return None


def find_sycl_runtime(
    libs: dict[str, str] | None = None,
    *,
    selected_engine_root: Path | None = None,
) -> str | None:
    """Resolve SYCL runtime for the selected engine bundle first, then host fallback (#812).

    When a complete engine bundle is selected, NEVER steals `libsycl.so.9` from an unrelated
    or incomplete managed directory.
    """
    sel_root = selected_engine_root if selected_engine_root is not None else find_selected_engine_root()
    if sel_root is not None:
        bundle_sycl = find_bundle_sycl_runtime(sel_root)
        if bundle_sycl is not None:
            return bundle_sycl
        return find_host_sycl_runtime(libs)
    host_sycl = find_host_sycl_runtime(libs)
    if host_sycl is not None:
        return host_sycl
    return find_unselected_managed_sycl_runtime()


def _level_zero_library(name: str, libs: dict[str, str], sycl: str | None) -> str | None:
    dirs = [Path(d) for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    if sycl:
        dirs.insert(0, Path(sycl).parent)
    for directory in dirs:
        for soname in (name + ".1", name):
            path = directory / soname
            if path.is_file():
                return str(path)
    return libs.get(name + ".1") or libs.get(name)


def _neo_version() -> str | None:
    """Installed Intel compute-runtime package version, independent of the loader ABI."""
    packages = ("libze-intel-gpu1", "intel-level-zero-gpu", "intel-opencl-icd")
    try:
        # Missing alternative packages can give a nonzero exit alongside valid rows.
        result = subprocess.run(
            ["dpkg-query", "-W", "-f=${Package} ${db:Status-Status} ${Version}\\n", *packages],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    versions = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "installed":
            versions[fields[0]] = fields[2]
    return next((versions[p] for p in packages if p in versions), None)


def check_asr_helper(bundle: Path | None) -> dict[str, Any]:
    """Check the managed helper's prerequisites without importing torch or starting ASR."""
    script = bundle / "serve" / "audio_helper_server.py" if bundle else None
    if not script or not script.is_file():
        return {
            "ok": False,
            "path": None,
            "script_present": False,
            "deps_checked": False,
            "detail": "audio_helper_server.py not installed",
        }
    override = os.environ.get("ARCANE_ASR_PYTHON", "").strip()
    if override:
        candidates: list[str] = [override]
    elif WINDOWS:
        candidates = []
        if os.environ.get("LOCALAPPDATA"):
            candidates.append(str(Path(os.environ["LOCALAPPDATA"]) / "Programs/Arcane/asr-venv/Scripts/python.exe"))
        candidates.append(sys.executable)
    else:
        candidates = [
            "/mnt/fast-ai/venvs/minimax-h3/bin/python3",
            "/home/steve/.venvs/vllm-xpu/bin/python3",
            sys.executable,
        ]
    python = next((p for c in candidates if (p := shutil.which(c))), None)
    status: dict[str, Any] = {
        "ok": False,
        "path": str(script),
        "python": python,
        "script_present": True,
        "deps_checked": False,
    }
    if not python:
        return {**status, "detail": "ASR Python interpreter not found"}
    try:
        probe = subprocess.run(
            [python, "-B", "-c", "from importlib.util import find_spec; "
             "print(', '.join(m for m in ('torch', 'transformers', 'numpy') if find_spec(m) is None))"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=3, check=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return {**status, "detail": "could not check ASR Python dependencies"}
    missing = probe.stdout.strip()
    if missing:
        return {**status, "deps_checked": True, "detail": f"missing Python modules: {missing}"}
    return {**status, "ok": True, "deps_checked": True, "detail": "script and Python dependencies found"}


def check_tts_helper(bundle: Path | None) -> dict[str, Any]:
    """Check the managed TTS launcher without loading a model or importing its dependencies."""
    script = bundle / "serve" / "tts_helper_server.py" if bundle else None
    if not script or not script.is_file():
        return {
            "ok": False,
            "path": None,
            "script_present": False,
            "deps_checked": False,
            "detail": "tts_helper_server.py not installed",
        }
    override = os.environ.get("ARCANE_TTS_PYTHON", "").strip()
    candidates = ["/mnt/fast-ai/venvs/arcane-tts/bin/python3", "/mnt/fast-ai/venvs/minimax-h3/bin/python3",
                  "/home/steve/.venvs/vllm-xpu/bin/python3"]
    if WINDOWS and os.environ.get("LOCALAPPDATA"):
        candidates.append(str(Path(os.environ["LOCALAPPDATA"]) / "Programs/Arcane/tts-venv/Scripts/python.exe"))
    candidates = [override] if override else [*candidates, sys.executable]
    python = next((p for c in candidates if (p := shutil.which(c))), None)
    return {
        "ok": bool(python),
        "path": str(script),
        "python": python,
        "script_present": True,
        "deps_checked": False,
        "detail": (
            "script and Python found (model dependencies unchecked)"
            if python
            else "TTS Python interpreter not found"
        ),
    }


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
    if WINDOWS or not dev.is_dir():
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
            "is_supported_arc": g.is_supported_arc,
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
        fd = os.open(str(lock_file), os.O_RDWR if WINDOWS else os.O_RDONLY)
    except OSError:
        if WINDOWS:
            return True, "lock unavailable"
        return False, ""
    try:
        with exclusive_lock(fd, blocking=False):
            return False, ""
    except OSError as exc:
        if WINDOWS:
            busy_errnos = {errno.EACCES, errno.EAGAIN}
            if hasattr(errno, "EDEADLK"):
                busy_errnos.add(errno.EDEADLK)
            if not isinstance(exc, BlockingIOError) and exc.errno not in busy_errnos:
                raise
        elif not isinstance(exc, BlockingIOError):
            raise
        owner = ""
        try:
            owner = owner_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass
        return True, owner
    finally:
        os.close(fd)


def _windows_sycl_gpus(locks: Path) -> list[GpuInfo]:
    """Keep Level Zero order, including repeated identical cards. Ignore OpenCL duplicates."""
    try:
        output = subprocess.check_output(
            ["sycl-ls"], text=True, stderr=subprocess.DEVNULL, timeout=8,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return []
    rows = []
    for line in output.splitlines():
        match = re.match(r"\s*\[level_zero:gpu(?::(\d+))?\](?:\[level_zero:(\d+)\])?\s*(.+)", line, re.I)
        if not match:
            continue
        index = int(match[1] or match[2] or len(rows))
        label = match[3].partition(",")[2].strip() or match[3]
        pci = re.search(r"\[(?:0x)?(?:8086:)?([0-9a-f]{4})\]", label, re.I)
        device = "0x" + pci[1].lower() if pci else ""
        profile = match_gpu(device, label)
        busy, owner = _is_card_locked(locks, index)
        rows.append(GpuInfo(index, f"level_zero:{index}", B70_PCI_VENDOR, device, label,
                            profile.key == "b70", float(profile.assumed_vram_gib), busy, owner))
    return rows


def _windows_display_devices() -> list[tuple[str, str, str]]:
    """CIM inventory only. Do not load SYCL or trust 32-bit AdapterRAM for B70."""
    ps_exe = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    ps_bin = str(ps_exe) if ps_exe.is_file() else "powershell.exe"
    try:
        output = subprocess.check_output(
            [ps_bin, "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_VideoController -ErrorAction Stop | Select-Object -ExpandProperty PNPDeviceID"],
            text=True, stderr=subprocess.DEVNULL, timeout=8,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return []
    found = []
    for slot in sorted(set(output.upper().splitlines())):
        match = re.match(r"PCI\\VEN_8086&DEV_([0-9A-F]{4})(?:&|\\|$)", slot)
        if match:
            found.append((slot, B70_PCI_VENDOR, "0x" + match[1].lower()))
    return found


def _windows_registry_display_devices() -> list[tuple[str, str, str]]:
    """Fallback Intel GPU inventory via HKLM display class registry (zero subprocess)."""
    found: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for ad in _windows_registry_intel_adapters():
        match_id = str(ad.get("matching_device_id") or "").upper()
        m = re.match(r"PCI\\VEN_8086&DEV_([0-9A-F]{4})(?:&|\\|$)", match_id)
        if not m:
            continue
        slot = f"REGISTRY\\{ad['subkey']}\\{match_id}"
        if slot in seen:
            continue
        seen.add(slot)
        found.append((slot, B70_PCI_VENDOR, "0x" + m.group(1).lower()))
    return found


def detect_intel_gpus(locks_dir: Path | None = None, *, include_bars: bool = False) -> list[GpuInfo]:
    """Identify Intel GPUs in PCI order on Linux or Level Zero order on Windows."""
    locks = locks_dir or get_locks_dir()
    pci_root = PCI_DEVICES
    found: list[tuple[str, str, str]] = []
    if WINDOWS:
        rows = _windows_sycl_gpus(locks)
        if rows:
            return rows
        found = _windows_display_devices()
        if not found:
            found = _windows_registry_display_devices()
    elif pci_root.is_dir():
        for dev in sorted(pci_root.iterdir()):
            try:
                vendor = (dev / "vendor").read_text().strip().lower()
                device = (dev / "device").read_text().strip().lower()
                cls = (dev / "class").read_text().strip().lower()
            except OSError:
                continue
            # Avoid treating unrelated class 12 accelerators (e.g. an NPU) as GPUs.
            if vendor != B70_PCI_VENDOR:
                continue
            if cls.startswith("0x03") or (cls.startswith("0x12") and match_gpu(device).chip == "PVC"):
                found.append((dev.name, vendor, device))

    gpus: list[GpuInfo] = []
    for idx, (slot, vendor, device) in enumerate(found):
        profile = match_gpu(device, vendor=vendor)
        is_b70 = profile.key == "b70"
        name = profile.name if profile is not UNKNOWN else f"Intel GPU ({vendor}:{device})"
        vram_gib = float(profile.assumed_vram_gib)
        if vram_gib and profile.key != "a770":
            name += f" {vram_gib:g} GiB ({profile.chip})"
        if WINDOWS:
            # Keep CIM/registry inventory cards out of automatic selection until sycl-ls confirms L0 ordinals.
            busy, owner = True, "inventory only (sycl-ls unavailable; Level Zero ordinal unverified)"
        else:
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
                bar_aperture_bytes=read_bar_aperture_bytes(slot) if include_bars else None,
            )
        )
    return gpus


def find_server_python() -> str | None:
    """Find a Python interpreter with aiohttp + jinja2 installed (for the pre-M9 inkling2 server.py only)."""
    cands: list[str] = []
    if os.environ.get("B70_SERVER_PYTHON"):
        cands.append(os.environ["B70_SERVER_PYTHON"])
    if WINDOWS:
        cands.extend([str(get_b70_home() / "venv" / "Scripts" / "python.exe"), sys.executable])
    else:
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
        for p in sorted(engines_dir.glob("llama-*/**/llama-server.exe" if WINDOWS else "llama-*/**/llama-server"), reverse=True):
            cands.append(str(p))
    # Known local lab installations (prefer native binary for fast universal fallback, then container wrapper)
    for pattern in () if WINDOWS else (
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
    ])
    if not WINDOWS:
        search.append(Path("/home/steve/b70-optimization-lab/tools/ctxkeeper/ctxkeeper.py"))
    for p in search:
        if p.is_file():
            return str(p)
    return None


def add_runtime_path(env: dict[str, str], directory: Path) -> None:
    key = "PATH" if WINDOWS else "LD_LIBRARY_PATH"
    existing = env.get(key, "")
    env[key] = str(directory) + (PATH_SEPARATOR + existing if existing else "")


def build_sycl_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    if WINDOWS:
        env.setdefault("ZES_ENABLE_SYSMAN", "1")
        return env
    lib_dirs = find_sycl_lib_dirs()
    existing = env.get("LD_LIBRARY_PATH", "")
    parts = [d for d in lib_dirs if d not in existing.split(":")]
    if parts:
        env["LD_LIBRARY_PATH"] = ":".join(parts + ([existing] if existing else []))
    env.setdefault("ZES_ENABLE_SYSMAN", "1")
    return env


def gpu_filter_warning() -> str | None:
    """Report inherited filters without probing or guessing native ordinals."""
    active = [key for key in ("ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "SYCL_DEVICE_FILTER")
              if key in os.environ]
    if not active:
        return None
    return (
        f"GPU filters are set ({', '.join(active)}). PCI inventory IDs and availability "
        "do not describe filtered runtime card ordinals. Check the native startup PCI "
        "addresses before relying on a card number."
    )


def run_doctor(
    repo_root: Path | None = None,
    *,
    legacy_inkling: bool = False,
    selected_engine_root: Path | None = None,
    selected_engine_error: str | None = None,
) -> DoctorReport:
    warnings: list[str] = []
    if warning := gpu_filter_warning():
        warnings.append(warning)
    if selected_engine_root is not None:
        sel_root, sel_err = selected_engine_root, selected_engine_error
    elif selected_engine_error is not None:
        sel_root, sel_err = None, selected_engine_error
    else:
        sel_root, sel_err = resolve_selected_universal_engine_root(strict=False)
    if sel_err:
        warnings.append(f"Explicit engine selection is invalid: {sel_err}")
    if WINDOWS:
        gpus = detect_intel_gpus()
        cards = [g for g in gpus if g.is_b70]
        root = get_b70_home()
        root.mkdir(parents=True, exist_ok=True)
        meminfo = _read_meminfo_gib()
        total, available = read_mem_gib(meminfo)
        bundle_sycl = find_bundle_sycl_runtime(sel_root)
        host_sycl = find_host_sycl_runtime()
        if sel_err:
            sycl = None
            sycl_prov = "invalid_override"
        else:
            sycl = bundle_sycl or host_sycl
            sycl_prov = "selected_bundle" if bundle_sycl else ("host_fallback" if host_sycl else "missing")
        loader = _windows_dll("ze_loader.dll")
        if not loader:
            sys32_loader = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" / "ze_loader.dll"
            if sys32_loader.is_file():
                loader = str(sys32_loader)
        ze_gpu = _windows_ze_intel_gpu()
        warnings.append("Verify Resizable BAR separately on Windows.")
        if not gpus:
            warnings.append("No Intel GPU detected via sycl-ls, CIM, or display registry.")
        elif not gpus[0].pci_slot.startswith("level_zero:"):
            warnings.append(
                "sycl-ls not available on PATH; detected GPU(s) via Windows CIM/PCI inventory "
                "(indices are inventory only, not verified Level Zero ordinals)."
            )
        if msvcrt is None:
            warnings.append("No msvcrt. Cross-process file locks are unavailable.")
        if not cards:
            warnings.append("Windows could not confirm an Intel Arc Pro B70 (PCI 8086:e223)")
        if not sel_err and (not sycl or not loader):
            warnings.append("Check the oneAPI command prompt PATH and Intel Arc Pro Windows driver")
        elif sel_root is not None and bundle_sycl is None and host_sycl is not None:
            warnings.append(
                f"Selected engine root ({sel_root.name}) has no bundled SYCL DLL; host PATH runtime found ({host_sycl}) "
                "but loader compatibility is not guaranteed"
            )
        return DoctorReport(
            os_name=f"Windows {platform.release()}" if os.name == "nt" else "Windows", glibc_version="n/a", glibc_ok=None,
            gpus=gpus, b70_count=len(cards), free_b70_cards=[g.index for g in cards if not g.busy],
            supported_arc_count=sum(1 for g in gpus if g.is_supported_arc),
            free_supported_arc_cards=[g.index for g in gpus if g.is_supported_arc and not g.busy],
            sycl_lib_path=sycl, sycl_ok=sycl is not None, ze_loader=loader,
            ze_intel_gpu=ze_gpu,
            ram_total_gib=total, ram_avail_gib=available,
            swap_total_gib=meminfo.get("SwapTotal"), swap_free_gib=meminfo.get("SwapFree"),
            disk_free_gib=round(shutil.disk_usage(root).free / 1024**3, 1),
            server_python=find_server_python(), llama_server=find_llama_server(),
            ctxkeeper_path=find_ctxkeeper(repo_root),
            ffmpeg=shutil.which("ffmpeg"), ffprobe=shutil.which("ffprobe"), warnings=warnings,
            selected_engine_root=str(sel_root) if sel_root is not None else None,
            selected_bundle_sycl_path=bundle_sycl,
            host_sycl_path=host_sycl,
            sycl_provenance=sycl_prov,
            selected_engine_error=sel_err,
        )

    glibc_ver, glibc_ok = parse_glibc_version()
    gpus = detect_intel_gpus(include_bars=True)
    b70s = [g for g in gpus if g.is_b70]
    free_b70 = [g.index for g in b70s if not g.busy]
    libs = _ldconfig_libraries()
    bundle_sycl = find_bundle_sycl_runtime(sel_root)
    host_sycl = find_host_sycl_runtime(libs)
    unselected_managed_sycl = (
        None
        if (sel_err is not None or sel_root is not None or host_sycl is not None)
        else find_unselected_managed_sycl_runtime()
    )
    if sel_err:
        sycl = None
        sycl_prov = "invalid_override"
    else:
        sycl = bundle_sycl or host_sycl or unselected_managed_sycl
        sycl_prov = (
            "selected_bundle"
            if bundle_sycl
            else ("host_fallback" if host_sycl else ("unselected_managed" if unselected_managed_sycl else "missing"))
        )
    meminfo = _read_meminfo_gib()
    ram_total, ram_avail = read_mem_gib(meminfo)
    disk_path = get_b70_home()
    disk_path.mkdir(parents=True, exist_ok=True)
    disk_free = round(shutil.disk_usage(disk_path).free / (1024**3), 1)
    srv_py = find_server_python()
    llama_srv = find_llama_server()
    ctxk = find_ctxkeeper(repo_root)

    fixes: list[str] = []
    for gpu in gpus:
        if gpu.full_bar is False:
            warnings.append(f"PCI inventory ID {gpu.index} PCIe Resizable BAR aperture is smaller than its VRAM "
                            f"({gpu.bar_aperture_bytes / 1024**2:g} MiB vs {gpu.vram_gib:g} GiB)")
    if "MemAvailable" in meminfo and ram_avail < 2:
        warnings.append(f"Low host RAM headroom ({ram_avail:.1f} GiB available)")
    if meminfo.get("SwapTotal", 0) > 0 and meminfo.get("SwapFree", 1) < 0.5:
        warnings.append(f"Low swap headroom ({meminfo['SwapFree']:.1f} GiB free)")
    if not glibc_ok:
        warnings.append(f"glibc {glibc_ver} < 2.39 (prebuilt bmg_g31 release targets Ubuntu 24.04+)")
    if gpus and not b70s:
        if any(g.is_supported_arc for g in gpus):
            warnings.append(
                "Detected Intel Arc B-series card(s) (B60/B50/B580/B570) but no Arc Pro B70. "
                "These BMG-G21 cards need a matching intel_gpu_bmg_g21 build "
                "(arcane/scripts/make-release.sh --gpu-target bmg_g21); the pinned bundle targets BMG-G31."
            )
        else:
            warnings.append("The pinned Arcane bundle targets BMG-G31. Other Intel GPUs need a matching build.")
    if not gpus:
        warnings.append("No Intel Arc Pro B70 (PCI 8086:e223) detected")
        fixes.append("Ensure Intel Xe/i915 + Level Zero GPU drivers are installed and user is in 'render'/'video' groups.")
    explicit_env_selection = bool(
        os.environ.get("B70_ENGINE_DIR")
        or os.environ.get("B70_UNIVERSAL_ENGINE_DIR")
        or os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
    )
    sel_under_engines = False
    if sel_root is not None:
        try:
            sel_root.resolve().relative_to((disk_path / "engines").resolve())
            sel_under_engines = True
        except ValueError:
            sel_under_engines = False
    if sel_root is not None and bundle_sycl is None and (explicit_env_selection or sel_under_engines):
        if host_sycl is None:
            warnings.append(
                f"Selected engine root ({sel_root.name}) has no bundled libsycl.so.9 and no host SYCL runtime was found"
            )
            fixes.append("Reinstall the bundled runtime: b70 pull --engine-only --force")
        else:
            warnings.append(
                f"Selected engine root ({sel_root.name}) has no bundled libsycl.so.9; host SYCL runtime found ({host_sycl}) "
                "but loader compatibility with the selected bundle is not guaranteed"
            )
    elif not sel_err and sycl is None and any(
        p.is_dir()
        for pat in UNIFIED_ENGINE_DIR_PATTERNS
        for p in (disk_path / "engines").glob(pat)
    ):
        warnings.append("A B70 runtime directory exists, but libsycl.so.9 was not found")
        fixes.append("Reinstall the bundled runtime: b70 pull --engine-only --force")
    if legacy_inkling and not srv_py:
        warnings.append("The legacy Inkling server.py requires Python with aiohttp and jinja2")
        fixes.append(
            f"Create server venv: python3 -m venv {get_b70_home() / 'venv'} && "
            f"{get_b70_home() / 'venv/bin/pip'} install aiohttp jinja2 pillow"
        )
    if disk_free < 20.0:
        warnings.append(f"Low free disk space ({disk_free:.1f} GiB free in {disk_path})")

    lz_sycl_hint = bundle_sycl or (
        str(sel_root / "lib" / "libsycl.so.9") if sel_root is not None and (sel_root / "lib").is_dir() else host_sycl
    )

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
        swap_total_gib=meminfo.get("SwapTotal"),
        swap_free_gib=meminfo.get("SwapFree"),
        ze_loader=_level_zero_library("libze_loader.so", libs, lz_sycl_hint),
        ze_intel_gpu=_level_zero_library("libze_intel_gpu.so", libs, lz_sycl_hint),
        neo_version=_neo_version(),
        ffmpeg=shutil.which("ffmpeg"),
        ffprobe=shutil.which("ffprobe"),
        disk_free_gib=disk_free,
        server_python=srv_py,
        llama_server=llama_srv,
        ctxkeeper_path=ctxk,
        warnings=warnings,
        fixes=fixes,
        supported_arc_count=sum(1 for g in gpus if g.is_supported_arc),
        free_supported_arc_cards=[g.index for g in gpus if g.is_supported_arc and not g.busy],
        selected_engine_root=str(sel_root) if sel_root is not None else None,
        selected_bundle_sycl_path=bundle_sycl,
        host_sycl_path=host_sycl,
        sycl_provenance=sycl_prov,
        selected_engine_error=sel_err,
    )


def read_host_cache_env_summary(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Summarize active host-cache and Inkling snapshot env knobs for `b70 doctor` (#804 / #815)."""
    env = os.environ if environ is None else environ
    b70_flag = env.get("B70_HOST_CACHE")
    b70_mb = env.get("B70_HOST_CACHE_MB")
    ink_flag = env.get("INK_SNAP")
    ink_mb = env.get("INK_SNAP_MAX_MB")
    b70_disabled = b70_flag is not None and str(b70_flag).lower() in ("0", "false", "off")
    ink_disabled = False
    if ink_flag is not None and str(ink_flag) != "":
        m = re.match(r"^[ \t\n\v\f\r]*([+-]?[0-9]+)", str(ink_flag))
        ink_disabled = (int(m.group(1)) if m else 0) == 0
    if ink_disabled:
        ink_knob, ink_eff = "INK_SNAP", "disabled (INK_SNAP=0)"
    elif ink_mb not in (None, ""):
        ink_knob, ink_eff = "INK_SNAP_MAX_MB", f"{ink_mb} MiB (explicit INK_SNAP_MAX_MB)"
    elif b70_disabled or b70_mb == "0":
        ink_knob, ink_eff = "INK_SNAP", "disabled (forwarded from B70_HOST_CACHE)"
    elif b70_mb not in (None, ""):
        ink_knob, ink_eff = "INK_SNAP_MAX_MB", f"{b70_mb} MiB (forwarded from B70_HOST_CACHE_MB)"
    else:
        ink_knob, ink_eff = "INK_SNAP_MAX_MB", "1024 MiB default (clamped downward on multi-replica low-RAM hosts)"
    return {
        "b70_host_cache": b70_flag if b70_flag not in (None, "") else None,
        "b70_host_cache_mb": b70_mb if b70_mb not in (None, "") else None,
        "ink_snap": ink_flag if ink_flag not in (None, "") else None,
        "ink_snap_max_mb": ink_mb if ink_mb not in (None, "") else None,
        "inkling_effective_knob": ink_knob,
        "inkling_effective_summary": ink_eff,
    }


def report_to_dict(rep: DoctorReport, *, verbose: bool = False) -> dict[str, Any]:
    from .doctor import SCHEMA_VERSION, evaluate_doctor_v2_checks

    return {
        "schema_version": SCHEMA_VERSION,
        "os": rep.os_name,
        "glibc": {"version": rep.glibc_version, "ok": rep.glibc_ok},
        "gpus": [
            {
                "index": g.index,
                "pci_slot": g.pci_slot,
                "vendor": g.vendor,
                "device": g.device or None,
                "name": g.name,
                "is_b70": g.is_b70,
                "is_supported_arc": g.is_supported_arc,
                "vram_gib": g.vram_gib,
                "gpu_profile": g.profile.key,
                "xe_arch": g.profile.xe_arch,
                "chip": g.profile.chip,
                "dpas": g.profile.dpas,
                "slm_bytes": g.profile.slm_bytes,
                "subgroup_sizes": list(g.profile.subgroup_sizes),
                "shared_memory": g.profile.shared_memory,
                "safe_vram_gib": g.safe_vram_gib(rep.ram_avail_gib),
                "p2p_expectation": g.profile.p2p,
                "build_target": g.profile.build_target,
                "busy": g.busy,
                "owner": g.owner,
                "rebar": {"aperture_bytes": g.bar_aperture_bytes, "full_vram": g.full_bar},
            }
            for g in rep.gpus
        ],
        "b70_count": rep.b70_count,
        "free_b70_cards": rep.free_b70_cards,
        "supported_arc_count": rep.supported_arc_count,
        "free_supported_arc_cards": rep.free_supported_arc_cards,
        "sycl_runtime": {
            "ok": rep.sycl_ok,
            "path": rep.sycl_lib_path,
            "provenance": rep.sycl_provenance,
            "selected_engine_root": rep.selected_engine_root,
            "selected_engine_error": rep.selected_engine_error,
            "selected_bundle_ok": rep.selected_bundle_sycl_path is not None,
            "selected_bundle_path": rep.selected_bundle_sycl_path,
            "host_ok": rep.host_sycl_path is not None,
            "host_path": rep.host_sycl_path,
        },
        "level_zero": {
            "ok": bool(rep.ze_loader and rep.ze_intel_gpu),
            "loader": rep.ze_loader,
            "intel_gpu": rep.ze_intel_gpu,
            "neo_version": rep.neo_version,
        },
        "ram_gib": {"total": rep.ram_total_gib, "available": rep.ram_avail_gib},
        "swap_gib": {"total": rep.swap_total_gib, "free": rep.swap_free_gib},
        "host_cache_env": read_host_cache_env_summary(),
        "ffmpeg": {"ok": bool(rep.ffmpeg), "path": rep.ffmpeg, "ffprobe": rep.ffprobe},
        "asr_helper": rep.asr_helper,
        "tts_helper": rep.tts_helper,
        "disk_free_gib": rep.disk_free_gib,
        "server_python": rep.server_python,
        "llama_server": rep.llama_server,
        "ctxkeeper": rep.ctxkeeper_path,
        "warnings": rep.warnings,
        "fixes": rep.fixes,
        "checks_v2": evaluate_doctor_v2_checks(rep, verbose=verbose),
    }
