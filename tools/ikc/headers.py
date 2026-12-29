# SPDX-License-Identifier: Apache-2.0
"""Source-only checks for environment reads and persistent mutable state."""
from pathlib import Path
import re
from typing import Dict, List, Optional, Set

from .common import read_json, gate


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


_LEXEME = re.compile(
    r'(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)|R"(?P<tag>[^ ()\\\n]{0,16})\([\s\S]*?\)(?P=tag)"'
    r'|"(?:\\[\s\S]|[^"\\])*"|(?<!\w)\'(?:\\[\s\S]|[^\'\\])*\'')
ENV_READ_RE = re.compile(r"\b(?:(?:std::)?getenv|secure_getenv|environ)\b|\benv_\w+\s*\(")
DIRECT_GETENV_RE = re.compile(r"\b(?:getenv|secure_getenv|environ)\b")
INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include\s*(?:"([^"\n]+)"|<([^>\n]+)>)', re.M)


def _mask(match):
    return re.sub(r"[^\n]", " ", match[0])


def strip_cpp_comments(src):
    return _LEXEME.sub(lambda m: _mask(m) if m["comment"] else m[0], src)


def strip_cpp_comments_and_strings(src):
    return _LEXEME.sub(_mask, src)


def _include_search_dirs(include_root_r: Path) -> List[Path]:
    """Flat include search for source trees using one -I per subdirectory."""
    dirs: List[Path] = [include_root_r]
    for child in sorted(include_root_r.iterdir()):
        if child.is_dir():
            dirs.append(child.resolve())
    kernels_dir = include_root_r / "kernels"
    if kernels_dir.is_dir():
        for child in sorted(kernels_dir.iterdir()):
            if child.is_dir():
                dirs.append(child.resolve())
    # Deduplicate preserving deterministic order.
    seen: Set[Path] = set()
    unique: List[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def _find_env_chain(
    start: str,
    direct_hits: Dict[str, List[str]],
    include_map: Dict[str, List[str]],
    seen: Optional[Set[str]] = None,
) -> Optional[List[str]]:
    if seen is None:
        seen = set()
    if start in seen:
        return None
    seen.add(start)
    if start in direct_hits:
        return [start]
    for dep in include_map.get(start, []):
        sub = _find_env_chain(dep, direct_hits, include_map, seen)
        if sub is not None:
            return [start] + sub
    return None


def _function_declaration(decl, block, raw):
    head, paren, params = decl.partition("(")
    params = params.lstrip()
    if not paren or params.startswith("*") or re.search(r"\bthread_local\b", head):
        return False
    if (block and ")" in params) or params.startswith("..."):
        return True
    if params.startswith(")"):
        # A masked string or character initializer also looks like empty ().
        return not re.search(r"""\(\s*["']""", strip_cpp_comments(raw))
    # Require a declarator or a recognizable type at the start of the
    # parameter list. A bare name like ctx can be a constructor argument.
    return bool(re.match(
        r"[\w:]+(?:<[^()]*>)?(?:\s+[a-zA-Z_]\w*|\s*[*&]|\s*\(\s*[*&]\s*\w*\s*\)\s*[(\[])|"
        r"(?:void|bool|char|short|int|long|signed|unsigned|float|double|auto|"
        r"[\w:]+_t|(?:\w+::)*[A-Z]\w*)\s*[,)]", params))


def mutable_sites(source, clean=None):
    """Lexical C++ audit. Inspect declarations at namespace scope and explicit
    static/thread storage in any scope, including single-line function bodies.
    Ignore function declarations, type members, aliases and constant objects.
    """
    if clean is None:
        clean = strip_cpp_comments_and_strings(source)
    clean = re.sub(r"(?m)^[ \t]*#(?:[^\n\\]|\\.)*(?:\\\n(?:[^\n\\]|\\.)*)*", _mask, clean)
    namespace = [True]
    start = 0
    for delim in re.finditer(r"[{};]", clean):
        part = clean[start:delim.start()]
        offset = start + len(part) - len(part.lstrip())
        start = delim.end()
        top = namespace[-1]
        if delim[0] == "}":
            if len(namespace) > 1:
                namespace.pop()
            continue
        if delim[0] == "{":
            namespace.append(top and bool(re.match(r"\s*(?:(?:inline\s+)?namespace\b|extern\s*$)", part)))
        storage = re.search(r"\b(?:static|thread_local)\b", part)
        if not (storage or top):
            continue
        text = " ".join(part.split())
        # Braced default arguments can leave a comma or shift expression
        # between the closing brace and the end of a function declaration.
        if not re.match(r"[a-zA-Z_:\[]", text) or re.match(
                r"(?:namespace|using|typedef|class|struct|enum|union|template|"
                r"static_assert|return|friend|inline namespace)\b", text):
            continue
        decl = re.sub(r"\balignas\([^)]*\)|\[\[.*?\]\]", "", text.split("=", 1)[0])
        if re.search(r"\b(?:constexpr|consteval)\b", decl) or re.search(r"\bconst\b", decl.split("*")[-1]):
            continue
        if _function_declaration(decl, delim[0] == "{", source[offset:delim.start()]):
            continue
        if not re.search(r"[\w>:]\s*[*&\s]+\w+", decl):
            continue
        line = clean.count("\n", 0, offset) + 1
        if delim[0] == "{":
            end = clean.find(";", start)
            if end != -1:
                text += " ".join(clean[start - 1:end + 1].split())
        else:
            text += ";"
        yield line, text


def _graph(include_root, scan_files, base, include_dirs=()):
    # Preserve the configured flat search order before any extra fixture directories.
    preferred = [include_root] + [include_root / d for d in include_dirs if (include_root / d).is_dir()]
    dirs = list(dict.fromkeys(preferred + _include_search_dirs(include_root)))
    direct, deps, getenv, state = {}, {}, {}, {}
    queue = list(scan_files)
    while queue:
        path = queue.pop()
        key = _rel(path, base)
        if key in deps:
            continue
        src = path.read_text(encoding="utf-8")
        clean = strip_cpp_comments_and_strings(src)
        hits = sorted(set(ENV_READ_RE.findall(clean)))
        if hits:
            direct[key] = hits
        getenv[key] = bool(DIRECT_GETENV_RE.search(clean))
        deps[key] = []
        state[key] = list(mutable_sites(src, clean))
        for quoted, angled in INCLUDE_RE.findall(strip_cpp_comments(src)):
            for folder in ([path.parent] if quoted else []) + dirs:
                candidate = folder / (quoted or angled)
                if candidate.is_file():
                    candidate = candidate.resolve()
                    if candidate.is_relative_to(include_root) or candidate.is_relative_to(base):
                        deps[key].append(_rel(candidate, base))
                        queue.append(candidate)
                    break
    return direct, deps, getenv, state


def _build_env_graph(include_root, scan_files, base):
    return _graph(include_root.resolve(), scan_files, base)[:3]


def _allowed(path, key):
    if path is None:
        return []
    doc = read_json(path)
    if not isinstance(doc, dict) or not isinstance(doc.get(key), list):
        raise ValueError(f"invalid {key} in {path}")
    return doc[key]


@gate
def cmd_env_check(args):
    root, inc = args.root.resolve(), args.include_root.resolve()
    base = args.repo_root.resolve()
    if inc == args.default_include.resolve() and not root.is_relative_to(inc):
        inc = next((p for p in (root, *root.parents) if p.name == "include"), root)
    if not inc.is_relative_to(base):
        base = inc.parent.parent if inc.parent.name == args.source_dir else inc.parent
    paths = [Path(p).resolve() for p in args.paths]
    if not paths:
        paths = sorted(p.resolve() for p in root.rglob("*") if p.suffix in (".h", ".hpp", ".hh", ".hxx"))
    if not paths or not all(p.is_file() for p in paths):
        raise ValueError(f"missing header or empty root: {paths or root}")

    env_allow, state_allow = set(), set()
    if not args.no_allowlist:
        # Never import exceptions from a different source tree into a fixture.
        local = inc == args.default_include.resolve()
        entries = _allowed(args.allowlist or (args.env_exceptions if local else None), "headers")
        if not all(isinstance(e, str) and e for e in entries) or len(set(entries)) != len(entries):
            raise ValueError("invalid or duplicate allowed header")
        env_allow.update(entries)
        state_path = args.mutable_allowlist or (args.state_exceptions if local else None)
        for e in _allowed(state_path, "sites"):
            if (not isinstance(e, dict) or not isinstance(e.get("header"), str)
                    or type(e.get("line")) is not int or not isinstance(e.get("declaration"), str)):
                raise ValueError("invalid mutable state exception")
            entry = (e["header"], e["line"], e["declaration"])
            if entry in state_allow:
                raise ValueError("duplicate mutable state exception")
            state_allow.add(entry)

    direct, deps, getenv, state = _graph(inc, paths, base, args.include_dirs)
    keys = {_rel(p, base) for p in paths}
    findings = []
    for key in sorted(keys):
        chain = _find_env_chain(key, direct, deps)
        if chain:
            findings.append(dict(header=key, kind="direct" if len(chain) == 1 else "transitive",
                                 chain=chain, tokens=direct[chain[-1]], direct_getenv=getenv[key]))
    violations = [f for f in findings if f["header"] not in env_allow]
    # State exceptions are tied to the declaring header and declaration, never its consumers.
    repo_root = args.repo_root.resolve()
    check_mutable_all = getattr(args, "check_mutable_all", False)
    sites = {(k, line, decl) for k in state for line, decl in state[k]
             if check_mutable_all
             or (base / k).is_relative_to(root)
             or not (base / k).is_relative_to(repo_root)}
    for key, line, decl in sorted(sites - state_allow):
        violations.append(dict(header=key, kind="mutable", line=line, declaration=decl))

    def in_scope(key):
        if key in keys:
            return True
        path = base / key
        return path.is_relative_to(root) and (not args.paths or not path.is_file())

    found = {f["header"] for f in findings}
    stale = sorted(k for k in env_allow - found if in_scope(k))
    stale += [f"{k}:{line}: {decl}" for k, line, decl in sorted(state_allow - sites) if in_scope(k)]
    ok = not violations and not (args.strict_allowlist and stale)
    return int(not ok), dict(ok=ok, scanned=len(paths), total_env_headers=len(findings),
                             direct_getenv=sum(f["direct_getenv"] for f in findings),
                             direct_any=sum(f["kind"] == "direct" for f in findings),
                             transitive_only=sum(f["kind"] == "transitive" for f in findings),
                             mutable_sites=len(sites), violations=violations, stale_allowlist=stale)
