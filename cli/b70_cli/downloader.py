"""Resumable HTTP downloader, SHA-256 verifier, and GitHub Release engine plugin installer."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from .catalog import B70_UNIVERSAL_RELEASE, INKLING2_RELEASE, ModelEntry, ModelFileSpec
from .gguf import split_shard_total_bytes
from .hardware import UNIFIED_ENGINE_DIR_PATTERNS, WINDOWS, exclusive_lock, executable, get_b70_home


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
    srv = d / "serve" / "universal_server.py"
    if not (unified and srv.is_file()):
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


def find_installed_inkling2_engine() -> Path | None:
    """Return a directory with bin/b70_engine|arcane + serve/universal_server.py, or a pre-M9 bin/ink_run + server.py bundle (unified Arcane / b70-runtime first)."""
    cands: list[Path] = []
    if os.environ.get("B70_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_ENGINE_DIR"]))
    engines_root = get_b70_home() / "engines"
    if engines_root.is_dir():
        for pattern in UNIFIED_ENGINE_DIR_PATTERNS:
            cands.extend(sorted(engines_root.glob(pattern), reverse=True))
        for d in sorted(engines_root.glob("inkling2-*"), reverse=True):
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


def find_installed_universal_engine() -> Path | None:
    """Find a native engine and serve/universal_server.py in a unified bundle."""
    cands: list[Path] = []
    if os.environ.get("B70_UNIVERSAL_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_UNIVERSAL_ENGINE_DIR"]))
    if os.environ.get("B70_ENGINE_DIR"):
        cands.append(Path(os.environ["B70_ENGINE_DIR"]))
    engines_root = get_b70_home() / "engines"
    if engines_root.is_dir():
        for pattern in UNIFIED_ENGINE_DIR_PATTERNS:
            cands.extend(sorted(engines_root.glob(pattern), reverse=True))
        for d in sorted(engines_root.glob("b70-universal-*"), reverse=True):
            cands.append(d)
    for d in cands:
        if executable(d / "bin" / "b70_engine").is_file() and (d / "serve" / "universal_server.py").is_file():
            return d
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


def pull_model(
    entry: ModelEntry,
    models_dir: Path | None = None,
    include_drafter: bool = True,
    include_vision: bool = False,
    include_engine: bool = True,
    ple_override: str | None = None,
) -> ModelEntry:
    """Download model GGUF(s) from HuggingFace + matching Tier-1 engine release if needed."""
    if include_engine and entry.engine == "inkling2":
        if not find_installed_inkling2_engine():
            install_inkling2_release(entry.release)
    elif include_engine and entry.engine == "b70-universal":
        if not find_installed_universal_engine():
            install_universal_release(entry.release)

    if not entry.files:
        raise ValueError(f"Model '{entry.id}' has no downloadable HuggingFace file manifest.")

    base_dir = models_dir or (get_b70_home() / "models")
    repo_slug = (entry.hf_repo or entry.id).replace("/", "--")
    dest_dir = base_dir / repo_slug
    dest_dir.mkdir(parents=True, exist_ok=True)

    headers: dict[str, str] = {}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    for spec in entry.files:
        if not spec.hf_repo:
            continue
        if spec.role == "vision" and not include_vision:
            continue
        if spec.role == "drafter_alt":
            # Only download fallback drafter if primary drafter failed
            continue
        if spec.role == "drafter" and not include_drafter:
            continue
        if spec.role == "engram" and ple_override is not None:
            continue

        dest = dest_dir / spec.filename
        url = hf_download_url(spec)
        print(f"Pulling {spec.filename} ({spec.role}) from {spec.hf_repo}...", file=sys.stderr)
        try:
            download_file(url, dest, expected_sha256=spec.sha256, headers=headers)
            if spec.role == "main":
                entry.local_path = str(dest)
            elif spec.role == "drafter":
                entry.drafter_path = str(dest)
            elif spec.role == "vision":
                entry.vision_path = str(dest)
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

    if entry.local_path:
        entry.size_bytes = split_shard_total_bytes(entry.local_path)
        if ple_override is not None:
            ple_p = Path(ple_override).expanduser()
            entry.ple_path = str(ple_p)
            try:
                is_split_in_dest = (
                    re.search(r"-(\d+)-of-(\d+)\.gguf$", ple_p.name) is not None
                    and ple_p.parent.resolve() == dest_dir.resolve()
                )
                if not is_split_in_dest and ple_p.is_file():
                    entry.size_bytes += ple_p.stat().st_size
            except OSError:
                pass
    return entry
