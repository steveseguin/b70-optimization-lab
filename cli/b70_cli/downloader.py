"""Resumable HTTP downloader, SHA-256 verifier, and GitHub Release engine plugin installer."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

from .catalog import (
    ARCANE_ARCHIVE_CAPS, ARCANE_GATED_ARCHS, B70_UNIVERSAL_RELEASE, INKLING2_RELEASE,
    QWEN35_EMBEDDED_MTP_ARCHS, QWEN4_DFLASH2_DRAFTERS, ModelEntry, ModelFileSpec,
    find_qwen4_ple, qwen4_dflash_config_error, qwen4_dflash_key, qwen4_implicit_embedding, standalone_ple_bytes,
)
from .gguf import split_shard_total_bytes
from .hardware import (
    UNIFIED_ENGINE_DIR_PATTERNS, WINDOWS, add_runtime_path, build_sycl_env, exclusive_lock, executable, get_b70_home,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{n} B"


def _resume_total(
    dest: Path,
    existing: int,
    content_range: str | None,
    content_length: str | None,
    expected_sha256: str,
) -> int:
    """Validate the response to an open-ended range before appending any bytes."""
    if content_length is not None and not re.fullmatch(r"[0-9]+", content_length.strip()):
        raise OSError(f"Invalid HTTP 206 Content-Length for {dest.name}")
    # Some servers omit Content-Range. Only a pinned digest can independently
    # verify the assembled file in that case.
    if content_range is None and expected_sha256 and content_length is not None:
        return existing + int(content_length)
    match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", (content_range or "").strip(), re.IGNORECASE)
    if not match:
        raise OSError(f"Missing or invalid HTTP 206 Content-Range for {dest.name}")
    start, end, total = map(int, match.groups())
    if start != existing or end < start or end + 1 != total:
        raise OSError(f"Unexpected HTTP 206 Content-Range for {dest.name}: {content_range}")
    if content_length is not None and existing + int(content_length) != total:
        raise OSError(f"HTTP 206 Content-Length disagrees with Content-Range for {dest.name}")
    return total


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str = "",
    headers: dict[str, str] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Resumable download to dest via dest.part with optional SHA-256 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lockfile in place so waiters and new callers lock the same inode.
    with dest.with_name(dest.name + ".lock").open("ab") as lock, exclusive_lock(lock.fileno()):
        return _download_file_locked(url, dest, expected_sha256, headers, progress_cb)


def _download_file_locked(
    url: str,
    dest: Path,
    expected_sha256: str,
    headers: dict[str, str] | None,
    progress_cb: Callable[[int, int], None] | None,
) -> Path:
    if dest.exists():
        if not expected_sha256 or sha256_file(dest) == expected_sha256.lower():
            return dest

    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    req_headers = {"User-Agent": "b70-cli/0.1.0"}
    if headers:
        req_headers.update(headers)
    if existing > 0:
        req_headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=req_headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code != 416 or not existing:
            raise
        with exc:
            content_range = (exc.headers or {}).get("Content-Range", "").strip()
            match = re.fullmatch(r"bytes \*/([0-9]+)", content_range, re.IGNORECASE)
            if not match or int(match[1]) != existing:
                raise OSError(f"HTTP 416 Content-Range does not confirm {existing} bytes for {dest.name}") from exc
        resp = None

    if resp is not None:
        with resp:
            status = getattr(resp, "status", 200)
            content_length = resp.headers.get("Content-Length")
            if status == 206:
                mode = "ab"
                total = _resume_total(dest, existing, resp.headers.get("Content-Range"), content_length, expected_sha256)
            else:
                mode = "wb"
                existing = 0
                total = int(content_length or 0)
            done = existing
            last_report = 0
            with part.open(mode) as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if progress_cb:
                        progress_cb(done, total)
                    elif done - last_report >= (16 << 20) or (total and done == total):
                        pct = f" ({100.0 * done / total:.1f}%)" if total else ""
                        print(f"\r  downloading {dest.name}: {_format_bytes(done)}{pct}   ", end="", file=sys.stderr, flush=True)
                        last_report = done
            if not progress_cb:
                print("", file=sys.stderr)
            if (status == 206 or content_length is not None) and done != total:
                raise OSError(
                    f"Incomplete download for {dest.name}: received {done - existing} "
                    f"of {total - existing} bytes; retry to resume"
                )

    if expected_sha256:
        actual = sha256_file(part)
        if actual != expected_sha256.lower():
            part.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256.lower()}, got {actual}"
            )

    part.replace(dest)
    return dest


def hf_download_url(spec: ModelFileSpec) -> str:
    path = f"{spec.hf_subdir}/{spec.filename}" if spec.hf_subdir else spec.filename
    return f"https://huggingface.co/{spec.hf_repo}/resolve/{spec.revision}/{path}?download=true"


def inkling_native_serve_supported(d: Path) -> bool:
    """True when the bundle's serve/universal_server.py + unified binary serve Inkling-2-Mini natively (post-M9).

    A manifest ``"inkling_native_serve"`` flag is authoritative either way. Without it, the bundled
    universal_server.py must itself carry the M9 Inkling serve path (Inkling arches and the ``--draft`` flag):
    pinned pre-M9 bundles such as arcane-v1.1-universal ship bin/b70_engine and a universal_server.py that
    rejects ``--draft`` and never formats Inkling chats, so they must keep the legacy server.py path.
    """
    unified = executable(d / "bin" / "b70_engine").is_file() or executable(d / "bin" / "arcane").is_file()
    return unified and _inkling_native_launcher_supported(d)


def _inkling_native_launcher_supported(d: Path) -> bool:
    srv = d / "serve" / "universal_server.py"
    if not srv.is_file():
        return False
    mpath = d / "manifest.json"
    if mpath.is_file():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        flag = manifest.get("inkling_native_serve") if isinstance(manifest, dict) else None
        if isinstance(flag, bool):
            return flag
    try:
        txt = srv.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return ('"--draft"' in txt or "'--draft'" in txt) and "INKLING2_ARCHS" in txt


def explicit_inkling2_worker(arch: str | None = None) -> Path | None:
    """Require an explicit worker's own native launcher (and arch support) before any managed lookup or transfer."""
    override = os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
    if not override:
        return None
    binary = Path(os.path.abspath(os.path.expanduser(override)))
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"--engine requires an executable Arcane binary: {binary}")
    # Both source builds (build/) and packaged workers (bin/) sit one level below the root.
    root = binary.parent.parent
    launcher = root / "serve" / "universal_server.py"
    if not launcher.is_file():
        raise FileNotFoundError(f"--engine {binary} is missing its Inkling-2 launcher: {launcher}")
    if not _inkling_native_launcher_supported(root):
        raise ValueError(
            f"--engine {binary} lacks native Inkling-2 serving support in {launcher}. "
            "Select a compatible Arcane build or bundle."
        )
    if arch:
        target_arch = arch.lower()
        try:
            supported = _advertises_arch(binary, target_arch)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Cannot verify native Inkling-2 support in --engine {binary}: {exc}") from exc
        if not supported:
            raise ValueError(
                f"--engine {binary} lacks native Inkling-2 ({target_arch}) support in advertised architectures."
            )
    return binary


_ENGINE_VER_RE = re.compile(r"v(\d+)\.(\d+)(?:\.(\d+))?(?=[^0-9]|$)")


def _engine_dir_sort_key(path: Path) -> tuple[tuple[int, int, int], str]:
    """Sort engine directories numerically by vMAJOR.MINOR[.PATCH] so v2.10 beats v2.9."""
    m = _ENGINE_VER_RE.search(path.name)
    ver = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else (0, 0, 0)
    return (ver, path.name)


def find_installed_inkling2_engine() -> Path | None:
    """Return a directory with bin/b70_engine|arcane + serve/universal_server.py, or a pre-M9 bin/ink_run + server.py bundle (unified Arcane / b70-runtime first)."""
    cands: list[Path] = []
    if os.environ.get("B70_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_ENGINE_DIR"]))
    engines_root = get_b70_home() / "engines"
    if engines_root.is_dir():
        for pattern in UNIFIED_ENGINE_DIR_PATTERNS:
            cands.extend(sorted(engines_root.glob(pattern), key=_engine_dir_sort_key, reverse=True))
        for d in sorted(engines_root.glob("inkling2-*"), key=_engine_dir_sort_key, reverse=True):
            cands.append(d)
    lab_serve = Path("/home/steve/inkling-serve")
    if not WINDOWS and lab_serve.is_dir():
        cands.append(lab_serve)
    for d in cands:
        # M9: a unified bundle serves Inkling-2 through serve/universal_server.py; a pre-M9 bundle needs
        # bin/ink_run + server.py (the legacy positional path, which a post-M9 b70_engine refuses).
        # A pre-M9 unified bundle (e.g. arcane-v1.1-universal) still serves Inkling through its legacy server.py.
        if inkling_native_serve_supported(d):
            return d
        unified = executable(d / "bin" / "b70_engine").is_file() or executable(d / "bin" / "arcane").is_file()
        if (unified or executable(d / "bin" / "ink_run").is_file()) and (d / "server.py").is_file():
            return d
    return None


BUNDLE_UPGRADE = (
    "Run 'b70 update' with an updated CLI or rebuild Arcane from main and select "
    "the matching bundle with B70_UNIVERSAL_ENGINE_DIR or --engine arcane/build/b70_engine."
)


def universal_engine_binary(root: Path) -> Path:
    """Use the same executable for preflight and the worker command."""
    override = os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
    if override:
        return Path(os.path.abspath(os.path.expanduser(override)))
    for folder in ("bin", "build"):
        for name in ("b70_engine", "arcane"):
            binary = executable(root / folder / name)
            if binary.is_file():
                return binary
    return executable(root / "bin" / "b70_engine")


def _worker_help(binary: Path) -> bytes:
    # Read the compiled --help text directly on native builds. No need to run
    # a downloaded binary during pull or copy its large AOT image into memory.
    with open(binary, "rb") as fh:
        if fh.read(4).startswith((b"\x7fELF", b"MZ")):
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as image:
                start = image.find(b"Architectures:")
                return image[start:start + 8192].split(b"\0", 1)[0] if start >= 0 else b""
    # A launcher script may select a different worker. Probe what it advertises.
    env = build_sycl_env()
    lib = binary.parent.parent / "lib"
    if lib.is_dir():
        add_runtime_path(env, lib)
    result = subprocess.run([str(binary), "--help"], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5, check=True)
    return result.stdout


def _advertises_arch(binary: Path, arch: str) -> bool:
    # --print-dispatch can echo an unknown GGUF architecture. Only trust the
    # worker's lists, not unrelated text (v1.6 mentions minicpm5 in chat code).
    help_text = _worker_help(binary)
    heading = re.search(rb"(?im)^\s*Architectures:\s*", help_text)
    if not heading:
        return False
    names = help_text[heading.end():].split(b"Usage:", 1)[0]
    if arch == "minicpm5":
        # BMG lists MiniCPM5 only in the prompt-lookup architecture list.
        names += b" " + help_text.partition(b"Supported GGUF architectures:")[2].split(b".", 1)[0]
    return arch.encode() in re.findall(rb"[\w-]+", names)


def supports_embedded_mtp(binary: Path) -> bool:
    """Generic --mtp is insufficient. Look for the no-draft nextn path."""
    marker = b"embedded-nextn"
    try:
        with binary.open("rb") as fh:
            tail = b""
            while chunk := fh.read(1024 * 1024):
                if not tail and chunk.startswith(b"#!"):
                    return marker in _worker_help(binary)
                data = tail + chunk
                if marker in data:
                    return True
                tail = data[1 - len(marker):]
    except (OSError, subprocess.SubprocessError):
        pass
    return False


def require_runtime(entry: ModelEntry, root: Path | None, *, embedded_mtp: bool = False) -> None:
    """Check the pin before installation, or the actual selected files before use."""
    arch = entry.architecture.lower()
    if embedded_mtp and arch in QWEN35_EMBEDDED_MTP_ARCHS:
        capability = "embedded-nextn"
        name = f"{arch} embedded-nextn MTP (--mtp without --draft)"
    elif arch in ARCANE_GATED_ARCHS:
        capability = arch
        name = f"MLA ({arch})" if arch in ("deepseek2", "glm4moelite") else arch
    else:
        return

    if root is None:
        release = entry.release or B70_UNIVERSAL_RELEASE
        tag = release.get("tag", "unknown")
        if capability not in ARCANE_ARCHIVE_CAPS.get((tag, release.get("asset_sha256")), ()):
            raise ValueError(f"Pinned Arcane release {tag} has no verified {name} support for {entry.id}. {BUNDLE_UPGRADE}")
        return

    binary = universal_engine_binary(root)
    try:
        if capability == "embedded-nextn":
            if not supports_embedded_mtp(binary):
                raise ValueError(f"Installed Arcane engine {binary} lacks {name} support. "
                                 f"Use --mtp 0 for plain inference. {BUNDLE_UPGRADE}")
        elif not _advertises_arch(binary, arch):
            raise ValueError(f"Installed Arcane engine {binary} does not advertise {name} support. {BUNDLE_UPGRADE}")
        if arch in ("lfm2", "lfm2moe", "minicpm5", "muse-glimmer"):
            server = root / "serve" / "universal_server.py"
            if not re.search(rf"\b{arch}\b", server.read_text(encoding="utf-8")):
                raise ValueError(f"Installed Arcane server {server} lacks {name} support. {BUNDLE_UPGRADE}")
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ValueError(f"Cannot verify {name} support in installed Arcane bundle {root} ({exc}). {BUNDLE_UPGRADE}") from exc


def find_installed_universal_engine() -> Path | None:
    """Find a native engine and serve/universal_server.py in a unified bundle."""
    override = os.environ.get("B70_UNIVERSAL_ENGINE_BIN")
    if override:
        binary = Path(os.path.abspath(os.path.expanduser(override)))
        if not binary.is_file():
            raise FileNotFoundError(f"Arcane --engine binary not found: {binary}")
        # A source checkout uses build/ (or build/<preset>/) instead of bin/. A separately installed
        # binary (or symlink to a build tree) can also use the launcher shipped alongside this source CLI.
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
                return root
        raise FileNotFoundError(f"No serve/universal_server.py for {binary}. Select a complete Arcane bundle.")
    cands: list[Path] = []
    if os.environ.get("B70_UNIVERSAL_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_UNIVERSAL_ENGINE_DIR"]))
    if os.environ.get("B70_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_ENGINE_DIR"]))
    engines_root = get_b70_home() / "engines"
    if engines_root.is_dir():
        for pattern in UNIFIED_ENGINE_DIR_PATTERNS:
            cands.extend(sorted(engines_root.glob(pattern), key=_engine_dir_sort_key, reverse=True))
        for d in sorted(engines_root.glob("b70-universal-*"), key=_engine_dir_sort_key, reverse=True):
            cands.append(d)
    for d in cands:
        if universal_engine_binary(d).is_file() and (d / "serve" / "universal_server.py").is_file():
            return d
    # Only discover complete PATH bundles. A lone binary is not a server.
    if binary := shutil.which("b70_engine"):
        root = Path(binary).absolute().parent.parent
        if (root / "serve" / "universal_server.py").is_file() and universal_engine_binary(root) == Path(binary).absolute():
            return root
    return None


def _install_engine_release(
    rel: dict,
    check_relpath: str,
    force: bool = False,
    local_tarball: Path | None = None,
) -> Path:
    """Download (or unpack local) engine release plugin into ~/.local/share/b70/engines/."""
    if WINDOWS and local_tarball is None and "ubuntu" in rel["asset_name"]:
        raise RuntimeError(
            "The pinned engine is Linux-only. Set B70_ENGINE_DIR to a native Windows bundle "
            "(bin/arcane.exe or bin/b70_engine.exe, plus serve/universal_server.py), or pull models with --no-engine."
        )
    engines_root = get_b70_home() / "engines"
    engines_root.mkdir(parents=True, exist_ok=True)
    target_name = rel["asset_name"].removesuffix(".tar.gz")
    # A local candidate must not warm-hit or replace the catalog's pinned release.
    # Keep it outside auto-discovery; select it explicitly with B70_ENGINE_DIR.
    if local_tarball is not None:
        tarball_path = Path(local_tarball)
        dest_dir = engines_root / "local" / sha256_file(tarball_path)
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
    else:
        dest_dir = engines_root / target_name

    # The shared managed pin is Universal even when called through the Inkling installer.
    # Do not impose this layout on legacy releases or explicitly supplied local archives.
    pinned_universal = local_tarball is None and rel["asset_name"] == B70_UNIVERSAL_RELEASE["asset_name"]
    server_relpath = "serve/universal_server.py"
    if not force and (dest_dir / "manifest.json").is_file():
        if pinned_universal:
            if executable(dest_dir / "bin/b70_engine").is_file() and (dest_dir / server_relpath).is_file():
                return dest_dir
        elif executable(dest_dir / check_relpath).is_file() or executable(dest_dir / "bin/b70_engine").is_file():
            return dest_dir

    if local_tarball is None:
        cache_dir = get_b70_home() / "cache" / "releases"
        cache_dir.mkdir(parents=True, exist_ok=True)
        tarball_path = cache_dir / rel["asset_name"]
        print(f"Fetching engine release {rel['tag']} from GitHub Releases...", file=sys.stderr)
        download_file(
            rel["asset_url"],
            tarball_path,
            expected_sha256=rel.get("asset_sha256", ""),
        )

    if local_tarball is not None:
        tmp_unpack = Path(tempfile.mkdtemp(prefix=".unpack-", dir=dest_dir.parent))
    else:
        tmp_unpack = engines_root / f".unpack-{target_name}"
        if tmp_unpack.exists():
            shutil.rmtree(tmp_unpack)
        tmp_unpack.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tarball_path, "r:gz") as tf:
            for member in tf.getmembers():
                mpath = Path(member.name)
                if mpath.is_absolute() or ".." in mpath.parts:
                    raise ValueError(f"Unsafe tarball member path: {member.name}")
            if sys.version_info >= (3, 12):
                tf.extractall(tmp_unpack, filter="data")
            else:
                tf.extractall(tmp_unpack)
        extracted = tmp_unpack / target_name
        if not extracted.is_dir():
            subs = [p for p in tmp_unpack.iterdir() if p.is_dir()]
            if len(subs) != 1:
                raise ValueError(f"Unexpected tarball layout inside {tarball_path}")
            extracted = subs[0]

        manifest_path = extracted / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for key, info in (manifest.get("binaries") or {}).items():
                bpath = extracted / info["path"]
                if not bpath.is_file():
                    raise ValueError(f"Missing binary {key} ({info['path']}) in release")
                if info.get("sha256") and sha256_file(bpath) != info["sha256"]:
                    raise ValueError(f"Checksum mismatch for {info['path']} inside release")

        if pinned_universal:
            for required in (manifest_path, executable(extracted / "bin/b70_engine"), extracted / server_relpath):
                if not required.is_file():
                    raise ValueError(f"Missing {required.relative_to(extracted)} in pinned Universal engine release")

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        extracted.rename(dest_dir)
    finally:
        if tmp_unpack.exists():
            shutil.rmtree(tmp_unpack)
        if local_tarball is None and tarball_path.exists():
            tarball_path.unlink(missing_ok=True)

    return dest_dir


def install_inkling2_release(
    release: dict | None = None,
    force: bool = False,
    local_tarball: Path | None = None,
) -> Path:
    return _install_engine_release(release or INKLING2_RELEASE, "bin/ink_run", force=force, local_tarball=local_tarball)


def install_universal_release(
    release: dict | None = None,
    force: bool = False,
    local_tarball: Path | None = None,
) -> Path:
    return _install_engine_release(release or B70_UNIVERSAL_RELEASE, "bin/b70_engine", force=force, local_tarball=local_tarball)


def ensure_universal_runtime(
    entry: ModelEntry, installed: Path | None, *, embedded_mtp: bool = False,
) -> Path:
    if installed is None:
        require_runtime(entry, None, embedded_mtp=embedded_mtp)
        installed = install_universal_release(entry.release)
    # An installer can also return a warm cache slot. Inspect the actual worker.
    require_runtime(entry, installed, embedded_mtp=embedded_mtp)
    return installed


def _directory_checkpoint(entry: ModelEntry) -> bool:
    return any(f.role == "main" and f.filename == "config.json" for f in entry.files)


def _selected_dflash(entry: ModelEntry, include_drafter: bool, dflash: str | None) -> str | None:
    if dflash is not None:
        if entry.architecture != "qwen4exp":
            raise ValueError("--dflash requires a Qwen4 (qwen4exp) target model")
        if not include_drafter:
            raise ValueError("--dflash cannot be combined with --no-drafter")
        return qwen4_dflash_key(dflash)
    if entry.architecture == "qwen4exp" and include_drafter:
        return "dblaze" if _directory_checkpoint(entry) else "radixark"
    return None


def selected_model_files(
    entry: ModelEntry, *, include_drafter: bool = True, include_vision: bool = False,
    include_audio: bool = False, include_tts: bool = False,
    ple_override: str | None = None, dflash: str | None = None,
) -> Iterator[ModelFileSpec]:
    """Select files for a normal pull; a fallback drafter is only tried after an HTTP error."""
    for spec in entry.files:
        if not spec.supported or not spec.hf_repo or spec.role == "drafter_alt":
            continue
        if spec.role == "vision" and not include_vision:
            continue
        if spec.role == "audio" and not include_audio:
            continue
        if spec.role in ("tts", "token2wav") and not include_tts:
            continue
        if spec.role == "drafter" and not include_drafter:
            continue
        if spec.is_embedding and ple_override is not None:
            continue
        yield spec
    key = _selected_dflash(entry, include_drafter, dflash)
    if key:
        draft = QWEN4_DFLASH2_DRAFTERS[key]
        digests = draft.get("sha256s") or {}
        for filename, size in draft["files"]:
            yield ModelFileSpec(
                filename,
                draft["hf_repo"],
                draft["revision"],
                size,
                sha256=digests.get(filename, ""),
                role="dflash",
            )


def pull_model(
    entry: ModelEntry,
    models_dir: Path | None = None,
    include_drafter: bool | None = None,
    include_vision: bool = False,
    include_engine: bool = True,
    ple_override: str | None = None,
    embedded_mtp: bool = False,
    dflash: str | None = None,
    include_audio: bool = False,
    include_tts: bool = False,
) -> ModelEntry:
    """Download a GGUF or directory checkpoint and its selected companions."""
    # Older Python callers pull only the original two Qwen4 GGUFs when this option is
    # omitted. The CLI always supplies the user's drafter preference explicitly.
    if include_drafter is None:
        include_drafter = entry.id != "qwen4-35b-a3b" or dflash is not None
    key = _selected_dflash(entry, include_drafter, dflash)
    draft_dir = None
    if dflash is not None and not key:
        draft_dir = Path(dflash).expanduser().resolve()
        reason = qwen4_dflash_config_error(draft_dir)
        if reason:
            raise ValueError(f"--dflash expects a Qwen4 DFlash-2 directory or dblaze|dblaze-v4|radixark: {reason}: {draft_dir}")

    if include_engine and entry.engine == "inkling2":
        if not explicit_inkling2_worker(entry.architecture) and not find_installed_inkling2_engine():
            install_inkling2_release(entry.release)
    elif include_engine and entry.engine == "b70-universal":
        ensure_universal_runtime(entry, find_installed_universal_engine(), embedded_mtp=embedded_mtp)

    if not entry.files:
        raise ValueError(f"Model '{entry.id}' has no downloadable HuggingFace file manifest.")

    base_dir = models_dir or (get_b70_home() / "models")
    repo_slug = (entry.hf_repo or entry.id).replace("/", "--")
    dest_dir = base_dir / repo_slug
    dest_dir.mkdir(parents=True, exist_ok=True)
    directory = _directory_checkpoint(entry)
    if key:
        parent = dest_dir.parent if directory else dest_dir
        draft_dir = parent / QWEN4_DFLASH2_DRAFTERS[key]["dir_name"]
        draft_dir.mkdir(parents=True, exist_ok=True)

    headers: dict[str, str] = {}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    for spec in selected_model_files(entry, include_drafter=include_drafter,
                                     include_vision=include_vision, include_audio=include_audio,
                                     include_tts=include_tts, ple_override=ple_override, dflash=dflash):
        if entry.architecture == "qwen4exp" and spec.is_embedding and not directory:
            sibling = qwen4_implicit_embedding(Path(entry.local_path), spec)
            if sibling:
                print(f"Using existing Qwen4 embedding shard {sibling}", file=sys.stderr)
                continue
        if spec.role in ("audio", "tts", "token2wav") and spec.hf_subdir:
            dest = dest_dir / spec.hf_subdir / spec.filename
        else:
            dest = (draft_dir if spec.role == "dflash" else dest_dir) / spec.filename
        url = hf_download_url(spec)
        print(f"Pulling {spec.filename} ({spec.role}) from {spec.hf_repo}...", file=sys.stderr)
        try:
            download_file(url, dest, expected_sha256=spec.sha256, headers=headers)
            if spec.role == "main":
                entry.local_path = str(dest_dir if directory else dest)
            elif spec.role == "drafter":
                entry.drafter_path = str(dest)
            elif spec.role == "vision":
                entry.vision_path = str(dest)
            elif spec.role == "engram" and spec.hf_subdir == "engram":
                entry.ple_path = str(dest)
        except urllib.error.HTTPError as exc:
            if spec.role == "drafter":
                print(
                    f"  note: optional drafter {spec.filename} unavailable ({exc.code}); checking fallback drafter...",
                    file=sys.stderr,
                )
                alt = next((s for s in entry.files if s.role == "drafter_alt" and s.hf_repo), None)
                if alt:
                    alt_dest = dest_dir / alt.filename
                    download_file(hf_download_url(alt), alt_dest, expected_sha256=alt.sha256, headers=headers)
                    entry.drafter_path = str(alt_dest)
            else:
                raise

    if entry.architecture == "qwen4exp":
        entry.drafter_path = str(draft_dir) if draft_dir else None
        entry.ple_path = None if directory else find_qwen4_ple(Path(entry.local_path))
    if ple_override is not None:
        entry.ple_path = str(Path(ple_override).expanduser())
    if directory:
        entry.size_bytes = sum(p.stat().st_size for p in dest_dir.glob("*.safetensors") if p.is_file())
    elif entry.local_path:
        entry.size_bytes = split_shard_total_bytes(entry.local_path)
        entry.size_bytes += standalone_ple_bytes(Path(entry.local_path), entry.ple_path)
    return entry
