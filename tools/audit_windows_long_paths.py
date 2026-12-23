#!/usr/bin/env python3
"""Audit tracked paths for default Windows long-path and filename failures.

Phase 1 of GitHub issue #604: inventory, live reference audit, and a dry-run
manifest for a shallow archive layout. This script never moves repository files.

Pure Python 3 standard library only. Does not touch GPUs or build anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

DEFAULT_WIN_ROOT = r"D:\a\b70-optimization-lab\b70-optimization-lab"
DEFAULT_LIMIT = 260
PROPOSED_MAX_WIN_LEN = 180
PROPOSED_HASH_HEX_LEN = 12
REPO_URL = "https://github.com/steveseguin/b70-optimization-lab"

LIVE_REF_SCAN_PREFIXES = (
    "arcane/scripts/",
    "scripts/",
    ".github/",
    "docs/",
    "tools/",
)
LIVE_REF_SCAN_ROOT_FILES = ("README.md",)
# Files that document or test literal over-limit archive examples must not
# count themselves as live cross-references.
SELF_EXCLUDED_FROM_REF_SCAN = frozenset(
    {
        "tools/audit_windows_long_paths.py",
        "tools/test_audit_windows_long_paths.py",
        "docs/windows-long-path-archive-plan.md",
    }
)

WINDOWS_INVALID_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
ARCHIVE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])archive[\\/](?:[^\s\"'<>()\[\]{},;`|*?:]+[\\/])*[^\s\"'<>()\[\]{},;`|*?:]+"
)
WINDOWS_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
    | {f"COM{sup}" for sup in ("¹", "²", "³")}
    | {f"LPT{sup}" for sup in ("¹", "²", "³")}
)


def _utf16_len(text: str) -> int:
    """Number of UTF-16 code units (WCHARs), excluding the NUL terminator."""
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def _truncate_utf16(text: str, max_units: int) -> str:
    """Longest prefix of ``text`` using at most ``max_units`` UTF-16 code units.

    Never splits a non-BMP character (surrogate pair).
    """
    if max_units <= 0:
        return ""
    if _utf16_len(text) <= max_units:
        return text
    out: list[str] = []
    used = 0
    for ch in text:
        units = 2 if ord(ch) > 0xFFFF else 1
        if used + units > max_units:
            break
        out.append(ch)
        used += units
    return "".join(out)


def windows_abs_path(rel: str, win_root: str = DEFAULT_WIN_ROOT) -> str:
    """Return the Windows absolute path string used for length checks."""
    return win_root.rstrip("\\/").replace("/", "\\") + "\\" + rel.replace("/", "\\")


def windows_path_length(rel: str, win_root: str = DEFAULT_WIN_ROOT) -> int:
    """Length of the Windows absolute path in UTF-16 code units (WCHARs)."""
    return _utf16_len(windows_abs_path(rel, win_root))


def has_colon(rel: str) -> bool:
    """Return True when a tracked repo-relative path contains ':'."""
    return ":" in rel


def is_archive_path(rel: str) -> bool:
    return rel == "archive" or rel.startswith("archive/")


def classify_path(rel: str) -> str:
    """Classify an over-limit path by whether live builds can depend on it."""
    return "historical_archive" if is_archive_path(rel) else "live_build_input"


def top_level_key(rel: str) -> str:
    return rel.split("/", 1)[0] if "/" in rel else "(root)"


def should_scan_for_refs(rel: str) -> bool:
    if rel in SELF_EXCLUDED_FROM_REF_SCAN:
        return False
    if rel in LIVE_REF_SCAN_ROOT_FILES:
        return True
    return rel.startswith(LIVE_REF_SCAN_PREFIXES)


def _is_reserved_stem(stem: str) -> bool:
    """Win32 reserved device check on the base name before the first dot."""
    return stem.split(".", 1)[0].rstrip(" ").upper() in WINDOWS_RESERVED_STEMS


def _avoid_reserved_stem(stem: str) -> str:
    """Insert '_' before the first dot so the device stem is no longer reserved."""
    if not _is_reserved_stem(stem):
        return stem
    head, sep, tail = stem.partition(".")
    return head.rstrip(" ") + "_" + sep + tail


def _fit_stem(stem: str, max_units: int) -> str:
    """Truncate stem to UTF-16 budget, ensuring a non-reserved first-dot stem."""
    base = _truncate_utf16(stem, max_units).rstrip(". ")
    if _is_reserved_stem(base):
        base = _truncate_utf16(stem, max(1, max_units - 1)).rstrip(". ")
    if not base:
        base = "f"
    return _avoid_reserved_stem(base)


def _clean_stem_and_ext(basename: str) -> tuple[str, str]:
    stem, ext = posixpath.splitext(basename)
    stem = WINDOWS_INVALID_CHARS_RE.sub("_", stem).rstrip(". ")
    ext = WINDOWS_INVALID_CHARS_RE.sub("_", ext).rstrip(". ")
    stem = _avoid_reserved_stem(stem)
    if not stem:
        stem = "file"
    return stem, ext


def propose_shallow_target(
    rel: str,
    win_root: str = DEFAULT_WIN_ROOT,
    max_win_len: int = PROPOSED_MAX_WIN_LEN,
    used_lower: set[str] | None = None,
    occupied_buckets: set[str] | None = None,
) -> str:
    """Map one archive path to archive/r/<sha256_12>/<basename_with_ext>.

    <hash12> is the first 12 hex chars of SHA-256 of the full repo-relative
    original path. Iterating callers pass `used_lower` (lowercase target paths
    already assigned) so rare hash-prefix collisions are resolved
    deterministically by extending the hex prefix. Existing archive/r buckets
    are reserved in their entirety, including non-directory entries.
    """
    if not is_archive_path(rel):
        raise ValueError(f"refusing to relocate non-archive path: {rel}")
    digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()
    stem, ext = _clean_stem_and_ext(posixpath.basename(rel))

    hex_len = PROPOSED_HASH_HEX_LEN
    while True:
        prefix_rel = f"archive/r/{digest[:hex_len]}/"
        if occupied_buckets is not None and digest[:hex_len] in occupied_buckets:
            if hex_len == len(digest):
                raise ValueError(f"all archive/r hash buckets occupied for {rel!r}")
            hex_len = min(len(digest), hex_len + 4)
            continue
        prefix_win_len = windows_path_length(prefix_rel, win_root)
        budget = max_win_len - prefix_win_len
        if budget < 8:
            raise ValueError(
                f"win_root {win_root!r} leaves too little room for a <= {max_win_len}-char path"
            )
        if _utf16_len(ext) >= budget:
            trimmed_ext = _truncate_utf16(ext, max(1, budget // 3)).rstrip(". ")
        else:
            trimmed_ext = ext
        stem_budget = budget - _utf16_len(trimmed_ext)
        trimmed_stem = _fit_stem(stem, stem_budget)
        target = prefix_rel + trimmed_stem + trimmed_ext
        if windows_path_length(target, win_root) > max_win_len:
            raise AssertionError(f"proposed path exceeds {max_win_len}: {target}")
        if used_lower is None or target.lower() not in used_lower:
            return target
        if hex_len < len(digest):
            hex_len = min(len(digest), hex_len + 4)
            continue
        # Astronomically unlikely fallback if the full SHA-256 prefix still collides.
        counter = 1
        while True:
            suffix = f"-{counter}"
            stem_room = budget - _utf16_len(trimmed_ext) - _utf16_len(suffix)
            if stem_room < 1:
                raise ValueError(
                    f"win_root {win_root!r} leaves too little room to disambiguate {rel!r}"
                )
            cand_stem = _fit_stem(trimmed_stem, stem_room)
            candidate = prefix_rel + cand_stem + suffix + trimmed_ext
            if candidate.lower() not in used_lower and windows_path_length(candidate, win_root) <= max_win_len:
                return candidate
            counter += 1


def find_archive_references(
    texts: Mapping[str, str] | Iterable[tuple[str, str]],
    over_limit_archive_paths: Iterable[str],
) -> list[dict]:
    """Find literal references to over-limit archive paths or their parent dirs.

    A reference matches either:
      * an exact over-limit archive file path (`match_type == "path"`), or
      * the immediate parent directory of at least one over-limit archive file
        (`match_type == "parent_dir"`), matched either alone or as a path prefix.

    Single-pass per text file: only lines containing `archive/` or `archive\\`
    are tokenized, then checked against O(1) sets.
    """
    items = texts.items() if isinstance(texts, Mapping) else texts
    over_set = {p for p in over_limit_archive_paths if is_archive_path(p)}
    parent_dirs = {
        posixpath.dirname(p)
        for p in over_set
        if posixpath.dirname(p) not in ("", "archive")
    }

    refs: list[dict] = []
    for source, text in items:
        for lineno, line in enumerate(text.splitlines(), 1):
            if "archive/" not in line and "archive\\" not in line:
                continue
            for match in ARCHIVE_TOKEN_RE.finditer(line):
                token = match.group(0).replace("\\", "/").rstrip(".")
                if token in over_set:
                    refs.append(
                        {
                            "source": source,
                            "line": lineno,
                            "match_type": "path",
                            "archive_ref": token,
                            "matched_text": match.group(0),
                        }
                    )
                    continue
                parts = token.split("/")
                for i in range(len(parts), 1, -1):
                    candidate = "/".join(parts[:i])
                    if candidate in parent_dirs:
                        refs.append(
                            {
                                "source": source,
                                "line": lineno,
                                "match_type": "parent_dir",
                                "archive_ref": candidate,
                                "matched_text": match.group(0),
                            }
                        )
                        break
    refs.sort(key=lambda r: (r["source"], r["line"], r["archive_ref"], r["matched_text"]))
    # Deduplicate identical reports on the same line (e.g. repeated token).
    deduped: list[dict] = []
    seen: set[tuple[str, int, str, str]] = set()
    for ref in refs:
        key = (ref["source"], ref["line"], ref["match_type"], ref["archive_ref"])
        if key not in seen:
            seen.add(key)
            deduped.append(ref)
    return deduped


def scan_repo_archive_refs(
    repo_root: Path,
    tracked_paths: Iterable[str],
    over_limit_archive_paths: Iterable[str],
) -> list[dict]:
    over_set = set(over_limit_archive_paths)
    if not over_set:
        return []
    texts: dict[str, str] = {}
    for rel in sorted(set(tracked_paths)):
        if not should_scan_for_refs(rel):
            continue
        full = repo_root / rel
        try:
            if not full.is_file():
                continue
            texts[rel] = full.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return find_archive_references(texts, over_set)


def audit_paths(
    paths: Sequence[str],
    win_root: str = DEFAULT_WIN_ROOT,
    limit: int = DEFAULT_LIMIT,
    archive_refs: list[dict] | None = None,
) -> dict:
    """Pure audit over an iterable of tracked repo-relative POSIX paths."""
    total_tracked = 0
    colon_names: list[str] = []
    over_limit: list[tuple[str, int]] = []
    by_top: dict[str, dict[str, int]] = {}
    longest_path: str | None = None
    longest_len = -1

    for rel in paths:
        total_tracked += 1
        wlen = windows_path_length(rel, win_root)
        is_colon = has_colon(rel)
        if is_colon:
            colon_names.append(rel)
        if wlen >= limit:
            over_limit.append((rel, wlen))
        top = top_level_key(rel)
        bucket = by_top.setdefault(top, {"total_tracked": 0, "absolute_260_plus": 0, "colon_paths": 0})
        bucket["total_tracked"] += 1
        if wlen >= limit:
            bucket["absolute_260_plus"] += 1
        if is_colon:
            bucket["colon_paths"] += 1
        if wlen > longest_len:
            longest_len = wlen
            longest_path = rel

    over_limit.sort(key=lambda item: (-item[1], item[0]))
    live_over = sorted(rel for rel, _ in over_limit if classify_path(rel) == "live_build_input")
    archive_over_count = sum(1 for rel, _ in over_limit if classify_path(rel) == "historical_archive")
    colon_names.sort()
    refs = archive_refs or []

    longest_info = None
    if longest_path is not None:
        longest_info = {
            "path": longest_path,
            "length": windows_path_length(longest_path, win_root),
            "windows_path": windows_abs_path(longest_path, win_root),
        }

    return {
        "win_root": win_root,
        "limit": limit,
        "limit_semantics": "windows absolute path length >= limit fails default MAX_PATH",
        "total_tracked": total_tracked,
        "colon_paths": len(colon_names),
        "colon_path_names": colon_names,
        "absolute_260_plus": len(over_limit),
        "classification": {
            "live_build_input": len(live_over),
            "historical_archive": archive_over_count,
        },
        "longest_path": longest_info,
        "by_top_level": {k: by_top[k] for k in sorted(by_top)},
        "live_over_limit_paths": live_over,
        "over_limit_archive_paths": sorted(rel for rel, _ in over_limit if is_archive_path(rel)),
        "archive_ref_count": len(refs),
        "archive_refs": refs,
    }


def build_shallow_plan(
    items: Iterable[Mapping[str, object]],
    win_root: str = DEFAULT_WIN_ROOT,
    limit: int = DEFAULT_LIMIT,
    max_win_len: int = PROPOSED_MAX_WIN_LEN,
    commit: str | None = None,
    occupied_paths: Iterable[str] = (),
) -> dict:
    """Build a deterministic plan without reusing any existing archive/r bucket."""
    rows = sorted(items, key=lambda row: str(row["path"]))
    entries: list[dict] = []
    used_lower: set[str] = set()
    max_proposed_len = 0
    occupied_buckets: set[str] = set()
    for path in occupied_paths:
        # Win32 ignores case and trailing dots/spaces in ordinary names.
        parts = [part.rstrip(". ").lower() for part in path.split("/")]
        if parts[0] != "archive":
            continue
        if len(parts) == 1 or (len(parts) == 2 and parts[1] == "r"):
            if rows:
                raise ValueError(f"archive/r parent is an occupied tracked path: {path!r}")
        if len(parts) >= 3 and parts[1] == "r":
            occupied_buckets.add(parts[2])

    for row in rows:
        old_path = str(row["path"])
        if not is_archive_path(old_path):
            raise ValueError(f"plan only relocates archive/ paths, got {old_path}")
        new_path = propose_shallow_target(
            old_path, win_root=win_root, max_win_len=max_win_len, used_lower=used_lower,
            occupied_buckets=occupied_buckets,
        )
        used_lower.add(new_path.lower())
        new_win_len = windows_path_length(new_path, win_root)
        max_proposed_len = max(max_proposed_len, new_win_len)
        entry = {
            "old_path": old_path,
            "new_path": new_path,
            "old_windows_length": windows_path_length(old_path, win_root),
            "new_windows_path": windows_abs_path(new_path, win_root),
            "new_windows_length": new_win_len,
            "mode": row.get("mode", "100644"),
            "blob_sha": row.get("blob_sha"),
            "size": row.get("size"),
        }
        if commit:
            entry["pinned_url"] = f"{REPO_URL}/blob/{commit}/{quote(old_path, safe='/')}"
        entries.append(entry)

    exact_targets = [e["new_path"] for e in entries]
    lower_targets = [p.lower() for p in exact_targets]
    collisions = len(exact_targets) - len(set(exact_targets))
    case_insensitive_collisions = len(lower_targets) - len(set(lower_targets))
    if collisions or case_insensitive_collisions:
        raise AssertionError("shallow archive plan produced target collisions")
    if max_proposed_len > max_win_len:
        raise AssertionError("shallow archive plan exceeded max_win_len")

    symlink_count = sum(1 for e in entries if e.get("mode") == "120000")
    return {
        "format_version": 1,
        "kind": "shallow-archive-layout-dry-run",
        "commit": commit,
        "win_root": win_root,
        "limit": limit,
        "max_proposed_win_len": max_win_len,
        "max_proposed_windows_length_observed": max_proposed_len,
        "file_count": len(entries),
        "symlink_count": symlink_count,
        "collisions": collisions,
        "case_insensitive_collisions": case_insensitive_collisions,
        "layout": "archive/r/<sha256_of_old_path_12>/<basename_truncated_with_ext>",
        "entries": entries,
    }


def _git_out(repo_root: Path, args: list[str], input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        input=input_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def git_tracked_paths(repo_root: Path) -> list[str]:
    raw = _git_out(repo_root, ["ls-files", "-z"])
    return [chunk.decode("utf-8") for chunk in raw.split(b"\0") if chunk]


def git_head_commit(repo_root: Path) -> str | None:
    try:
        return _git_out(repo_root, ["rev-parse", "HEAD"]).decode("ascii").strip()
    except subprocess.CalledProcessError:
        return None


def git_tree_entries(repo_root: Path, ref: str = "HEAD") -> dict[str, tuple[str, str]]:
    """Return tracked blob and gitlink paths with their mode and object ID."""
    raw = _git_out(repo_root, ["ls-tree", "-r", "-z", ref])
    blobs: dict[str, tuple[str, str]] = {}
    for entry in raw.split(b"\0"):
        if not entry or b"\t" not in entry:
            continue
        meta, path_b = entry.split(b"\t", 1)
        parts = meta.decode("ascii").split()
        if len(parts) >= 3 and parts[1] in ("blob", "commit"):
            blobs[path_b.decode("utf-8")] = (parts[0], parts[2])
    return blobs


def git_head_blob_entries(repo_root: Path) -> dict[str, tuple[str, str]]:
    """Return only Git blobs (including symlinks), not submodule gitlinks."""
    return {path: entry for path, entry in git_tree_entries(repo_root).items() if entry[0] != "160000"}


def git_head_blob_shas(repo_root: Path) -> dict[str, str]:
    """Return {repo_relative_path: git_blob_sha} from `git ls-tree -r -z HEAD`."""
    return {p: sha for p, (_, sha) in git_head_blob_entries(repo_root).items()}


def git_blob_sizes(repo_root: Path, blob_shas: Iterable[str]) -> dict[str, int]:
    unique = sorted(set(blob_shas))
    if not unique:
        return {}
    payload = ("\n".join(unique) + "\n").encode("ascii")
    out = _git_out(
        repo_root,
        ["cat-file", "--batch-check=%(objectname) %(objectsize)"],
        input_bytes=payload,
    )
    sizes: dict[str, int] = {}
    for line in out.decode("ascii").splitlines():
        sha, size_s = line.split()
        sizes[sha] = int(size_s)
    return sizes


def scan_tree_archive_refs(
    repo_root: Path,
    tree_entries: Mapping[str, tuple[str, str]],
    over_limit_archive_paths: Iterable[str],
) -> list[dict]:
    """Scan regular blobs from the already-pinned tree, never the working tree.

    Read small batches to avoid one Git process per source or materializing the
    entire reference corpus at once. Missing blobs fail the audit rather than
    silently becoming a report of zero references.
    """
    over_set = set(over_limit_archive_paths)
    if not over_set:
        return []
    sources = sorted(
        (path, sha) for path, (mode, sha) in tree_entries.items()
        if mode in ("100644", "100755") and should_scan_for_refs(path)
    )
    refs: list[dict] = []
    for start in range(0, len(sources), 32):
        batch = sources[start : start + 32]
        data = _git_out(
            repo_root, ["cat-file", "--batch"],
            input_bytes=("\n".join(sha for _, sha in batch) + "\n").encode("ascii"),
        )
        offset = 0
        texts: dict[str, str] = {}
        for path, sha in batch:
            end_header = data.find(b"\n", offset)
            if end_header < 0:
                raise RuntimeError(f"missing committed blob header for {path!r}")
            header = data[offset:end_header].decode("ascii").split()
            if len(header) != 3 or header[:2] != [sha, "blob"]:
                raise RuntimeError(f"cannot read committed blob for {path!r}: {header}")
            size = int(header[2])
            start_body = end_header + 1
            end_body = start_body + size
            if size < 0 or data[end_body:end_body + 1] != b"\n":
                raise RuntimeError(f"truncated committed blob for {path!r}")
            texts[path] = data[start_body:end_body].decode("utf-8", errors="replace")
            offset = end_body + 1
        if offset != len(data):
            raise RuntimeError("unexpected trailing committed blob data")
        refs.extend(find_archive_references(texts, over_set))
    return refs


def build_repo_shallow_plan(
    repo_root: Path,
    over_limit_archive_paths: Iterable[str],
    win_root: str = DEFAULT_WIN_ROOT,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    commit = git_head_commit(repo_root)
    if commit is None:
        raise RuntimeError("cannot plan archive relocation without a HEAD commit")
    return _build_pinned_shallow_plan(
        repo_root, over_limit_archive_paths, win_root, limit, commit,
        git_tree_entries(repo_root, commit),
    )


def _build_pinned_shallow_plan(
    repo_root: Path,
    over_limit_archive_paths: Iterable[str],
    win_root: str,
    limit: int,
    commit: str,
    blob_map: Mapping[str, tuple[str, str]],
) -> dict:
    wanted = sorted(set(over_limit_archive_paths))
    missing = [p for p in wanted if p not in blob_map or blob_map[p][0] == "160000"]
    if missing:
        raise RuntimeError(f"{len(missing)} over-limit paths are not blobs in HEAD, e.g. {missing[:3]}")
    sizes = git_blob_sizes(repo_root, [blob_map[p][1] for p in wanted])
    items = [
        {"path": p, "mode": blob_map[p][0], "blob_sha": blob_map[p][1], "size": sizes[blob_map[p][1]]}
        for p in wanted
    ]
    return build_shallow_plan(
        items, win_root=win_root, limit=limit, commit=commit, occupied_paths=blob_map,
    )


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None, repo_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--win-root", default=DEFAULT_WIN_ROOT, help="Windows checkout root")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="over-limit threshold (>= limit fails)")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root or Path(__file__).resolve().parent.parent,
        help="git repository root to audit (defaults to this repo)",
    )
    parser.add_argument(
        "--check-live-only",
        action="store_true",
        help="exit 1 if any non-archive/ path exceeds --limit or any tracked path contains ':'",
    )
    parser.add_argument("--json-out", type=Path, help="write full JSON audit report to this path")
    parser.add_argument(
        "--plan-manifest-out",
        type=Path,
        help="write dry-run shallow archive manifest and audit from pinned HEAD (no files moved)",
    )
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    commit = git_head_commit(root)
    tree_entries = None
    if args.plan_manifest_out:
        if commit is None:
            raise RuntimeError("cannot plan archive relocation without a HEAD commit")
        tree_entries = git_tree_entries(root, commit)
        tracked = list(tree_entries)
    else:
        # Keep the live-only checkout gate sensitive to staged paths.
        tracked = git_tracked_paths(root)

    # First pass without refs to find the over-limit archive set for ref scanning.
    prelim = audit_paths(tracked, win_root=args.win_root, limit=args.limit)
    if tree_entries is not None:
        refs = scan_tree_archive_refs(root, tree_entries, prelim["over_limit_archive_paths"])
    else:
        refs = scan_repo_archive_refs(root, tracked, prelim["over_limit_archive_paths"])
    report = audit_paths(tracked, win_root=args.win_root, limit=args.limit, archive_refs=refs)
    report["commit"] = commit
    report["source"] = "commit_tree" if tree_entries is not None else "index_and_worktree"

    plan = None
    if tree_entries is not None:
        plan = _build_pinned_shallow_plan(
            root, report["over_limit_archive_paths"], args.win_root, args.limit,
            commit, tree_entries,
        )
        _write_json(args.plan_manifest_out, plan)
    if args.json_out:
        _write_json(args.json_out, report)

    longest = report["longest_path"]
    longest_desc = f"{longest['length']} chars, {longest['path']}" if longest else "none"
    print(f"Windows long-path audit (root={args.win_root}, limit={args.limit})")
    print(f"  commit: {report['commit']}")
    print(f"  total_tracked: {report['total_tracked']}")
    print(f"  colon_paths: {report['colon_paths']}")
    print(
        f"  absolute_260_plus: {report['absolute_260_plus']} "
        f"(live_build_input={report['classification']['live_build_input']}, "
        f"historical_archive={report['classification']['historical_archive']})"
    )
    print(f"  longest_path: {longest_desc}")
    top_summary = ", ".join(
        f"{k}: {v['absolute_260_plus']}/{v['total_tracked']}" for k, v in report["by_top_level"].items()
    )
    print(f"  by_top_level (over_limit/tracked): {top_summary}")
    print(f"  archive_refs: {report['archive_ref_count']}")
    for ref in report["archive_refs"][:20]:
        print(f"    - {ref['source']}:{ref['line']} [{ref['match_type']}] {ref['archive_ref']}")
    if len(report["archive_refs"]) > 20:
        print(f"    ... {len(report['archive_refs']) - 20} more in JSON report")
    if plan is not None:
        print(
            f"  plan_manifest: {args.plan_manifest_out} "
            f"({plan['file_count']} entries, collisions={plan['collisions']}, "
            f"max proposed abs length={plan['max_proposed_windows_length_observed']})"
        )
    if args.json_out:
        print(f"  json_report: {args.json_out}")

    if args.check_live_only:
        failed = report["classification"]["live_build_input"] > 0 or report["colon_paths"] > 0
        if failed:
            print(
                "LIVE_CHECK: FAIL "
                f"(live_over_limit={report['classification']['live_build_input']}, "
                f"colon_paths={report['colon_paths']})"
            )
            return 1
        print("LIVE_CHECK: PASS (no over-limit live paths and no ':' in tracked paths)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
