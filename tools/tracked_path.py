"""Resolve repository-relative paths through Git-tracked, portable symlinks."""

from collections.abc import Callable
from pathlib import Path, PurePath


def resolve_tracked_links(repo: Path, relative: str | PurePath, is_tracked: Callable[[str], bool]) -> str | None:
    """Return the canonical path after checking every link. Callers check the target."""
    relative = Path(relative)
    if relative.is_absolute():
        return None
    pending = list(reversed(relative.parts))
    current = Path()
    followed = 0
    while pending:
        part = pending.pop()
        if part == "..":
            if not current.parts:
                return None
            current = current.parent
            continue
        current /= part
        path = repo / current
        if path.is_symlink():
            target = path.readlink()
            followed += 1
            if target.is_absolute() or followed > 40 or not is_tracked(current.as_posix()):
                return None
            current = current.parent
            pending.extend(reversed(target.parts))
    return current.as_posix()
