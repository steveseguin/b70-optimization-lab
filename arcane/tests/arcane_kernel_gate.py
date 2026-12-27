#!/usr/bin/env python3
"""Static and verification gates for the Intel Xe Kernel Blueprint (G0-G2).

Subcommands (pure Python stdlib, JSON output, exit 0=pass / 1=fail):
  env-check    Check for direct and transitive getenv()/env_*() reads.
  spill-check  Combine arcane_zeinfo.py (.ze_info) with ocloc stderr spill logs.
  isa-diff     Normalized Intel GPU disassembly diff (+ optional .ze_info check).
  abba-ci      Paired native/candidate Student-t + bootstrap one-sided CI gate.
  g0-validate  Validate a G0 kernel/layout specification manifest.
"""
import argparse
import difflib
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import arcane_zeinfo  # noqa: E402

ENV_READ_RE = re.compile(
    r"\b(?:std::)?getenv\b|\benv_(?:int|bool|float|double|str|flag|u32|size)\s*\("
)
DIRECT_GETENV_RE = re.compile(r"\b(?:std::)?getenv\b")
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
OCLOC_SPILL_RES = [
    re.compile(r"(?i)spill\s+memory\s+used\s*[:=]?\s*(\d+)"),
    re.compile(r"(?i)\bspill(?:_mem(?:ory)?)?_size\s*[:=]\s*(\d+)"),
    re.compile(r"(?i)\bspill_fill(?:_bytes)?\s*[:=]\s*(\d+)"),
    re.compile(r"(?i)\bspill\s*[:=]\s*(\d+)\s*(?:b|bytes?)?\b"),
]
DEFAULT_ALLOWLIST = SCRIPT_DIR / "kernel_gate_env_allowlist.json"


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def strip_cpp_comments(src: str) -> str:
    """Remove C/C++ comments while preserving string literals and newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = n if i + 1 >= n else i + 2
        elif c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                elif ch == quote:
                    i += 1
                    break
                else:
                    i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def strip_cpp_comments_and_strings(src: str) -> str:
    """Remove C/C++ comments and string/char literals while preserving newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = n if i + 1 >= n else i + 2
        elif c in ('"', "'"):
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == quote:
                    i += 1
                    break
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _include_search_dirs(include_root_r: Path) -> List[Path]:
    """Match arcane_include.py / scripts/build.sh flat -I include search directories."""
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


def _build_env_graph(
    include_root: Path, scan_files: Sequence[Path], base: Path
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, bool]]:
    include_root_r = include_root.resolve()
    search_dirs = _include_search_dirs(include_root_r)
    direct_hits: Dict[str, List[str]] = {}
    direct_getenv: Dict[str, bool] = {}
    include_map: Dict[str, List[str]] = {}
    queue: List[Path] = []
    visited: Set[Path] = set()

    for p in include_root_r.rglob("*.hpp"):
        queue.append(p.resolve())
    for p in include_root_r.rglob("*.h"):
        queue.append(p.resolve())
    for p in scan_files:
        queue.append(p.resolve())

    while queue:
        path = queue.pop()
        if path in visited or not path.is_file():
            continue
        visited.add(path)
        key = _rel(path, base)
        raw = path.read_text(encoding="utf-8", errors="replace")
        no_comments = strip_cpp_comments(raw)
        clean = strip_cpp_comments_and_strings(raw)
        matches = sorted(set(ENV_READ_RE.findall(clean)))
        if matches:
            direct_hits[key] = matches
        direct_getenv[key] = bool(DIRECT_GETENV_RE.search(clean))
        deps: List[str] = []
        for m in INCLUDE_RE.finditer(no_comments):
            inc = m.group(1)
            candidates = [(path.parent / inc).resolve()] + [(d / inc).resolve() for d in search_dirs]
            for cand in candidates:
                if cand.is_file():
                    try:
                        cand.relative_to(include_root_r)
                        inside = True
                    except ValueError:
                        inside = False
                    if inside or cand in visited:
                        deps.append(_rel(cand, base))
                        if cand not in visited:
                            queue.append(cand)
                        break
        include_map[key] = deps
    return direct_hits, include_map, direct_getenv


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


def cmd_env_check(args: argparse.Namespace) -> Tuple[int, dict]:
    root = args.root.resolve()
    include_root = args.include_root.resolve()
    base = REPO_ROOT if (root == (REPO_ROOT / "arcane/include/kernels").resolve()) else root.parent

    if args.paths:
        scan_files = sorted(Path(p).resolve() for p in args.paths)
    else:
        scan_files = sorted(
            p.resolve() for p in list(root.rglob("*.hpp")) + list(root.rglob("*.h"))
        )
    if not scan_files:
        return 1, {"error": f"No header files found under {root}"}

    direct_hits, include_map, direct_getenv = _build_env_graph(include_root, scan_files, base)
    findings: List[dict] = []
    for fpath in scan_files:
        key = _rel(fpath, base)
        chain = _find_env_chain(key, direct_hits, include_map)
        if chain is not None:
            leaf = chain[-1]
            findings.append(
                {
                    "header": key,
                    "kind": "direct" if len(chain) == 1 else "transitive",
                    "chain": chain,
                    "tokens": direct_hits[leaf],
                    "direct_getenv": bool(direct_getenv.get(key, False)),
                }
            )

    found_set = {f["header"] for f in findings}
    if args.write_allowlist:
        payload = {
            "schema": "arcane-kernel-gate-env-allowlist-v1",
            "note": (
                "Legacy grandfathered headers under arcane/include/kernels/ that directly or "
                "transitively reference getenv()/env_*(). Newly graduated headers must NOT be added here."
            ),
            "include_root": _rel(include_root, base),
            "headers": sorted(found_set),
        }
        args.allowlist.parent.mkdir(parents=True, exist_ok=True)
        args.allowlist.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0, {
            "wrote_allowlist": str(args.allowlist),
            "scanned": len(scan_files),
            "allowlisted": len(found_set),
            "direct_getenv": sum(1 for f in findings if f["direct_getenv"]),
            "direct_any": sum(1 for f in findings if f["kind"] == "direct"),
            "transitive_only": sum(1 for f in findings if f["kind"] == "transitive"),
        }

    allowlist_set: Set[str] = set()
    if not args.no_allowlist:
        if args.allowlist.is_file():
            data = json.loads(args.allowlist.read_text(encoding="utf-8"))
            allowlist_set = set(data.get("headers", []))
        elif not args.paths:
            return 1, {"error": f"Allowlist file not found: {args.allowlist}"}

    violations = [f for f in findings if f["header"] not in allowlist_set]
    stale_allowlist = (
        sorted(allowlist_set - found_set) if not args.paths and not args.no_allowlist else []
    )
    ok = not violations and (not args.strict_allowlist or not stale_allowlist)
    return (0 if ok else 1), {
        "ok": ok,
        "scanned": len(scan_files),
        "total_env_headers": len(findings),
        "direct_getenv": sum(1 for f in findings if f["direct_getenv"]),
        "direct_any": sum(1 for f in findings if f["kind"] == "direct"),
        "transitive_only": sum(1 for f in findings if f["kind"] == "transitive"),
        "violations": violations,
        "stale_allowlist": stale_allowlist,
    }


def parse_ocloc_log(text: str, source: str) -> List[dict]:
    hits: List[dict] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for pat in OCLOC_SPILL_RES:
            m = pat.search(line)
            if m:
                val = int(m.group(1))
                hits.append({"source": source, "line": lineno, "bytes": val, "text": line.strip()})
                break
    return hits


def _load_zeinfo(path: Path) -> dict:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return arcane_zeinfo.scan(path)


def cmd_spill_check(args: argparse.Namespace) -> Tuple[int, dict]:
    if not args.image and not args.ocloc_log:
        return 1, {"error": "Provide an image path and/or at least one --ocloc-log"}

    result: dict = {"ok": True}
    failures: List[str] = []

    if args.image:
        report = _load_zeinfo(args.image)
        result["zeinfo"] = report
        if args.baseline:
            ref = _load_zeinfo(args.baseline)
            new_or_changed = arcane_zeinfo.added_spills(report, ref)
            result["baseline_sha256"] = ref.get("sha256")
            result["new_or_changed"] = new_or_changed
            if new_or_changed:
                failures.append(f"new_or_changed spills vs baseline: {len(new_or_changed)}")
        if args.require_zero_all:
            if report.get("spills", 0) > 0:
                failures.append(f"spills={report['spills']} > 0")
            if report.get("private_kernels", 0) > 0:
                failures.append(f"private_kernels={report['private_kernels']} > 0")
            if report.get("thread_buffer_kernels", 0) > 0:
                failures.append(f"thread_buffer_kernels={report['thread_buffer_kernels']} > 0")

    log_hits: List[dict] = []
    nonzero_log_hits: List[dict] = []
    for log_path in args.ocloc_log:
        hits = parse_ocloc_log(log_path.read_text(encoding="utf-8", errors="replace"), str(log_path))
        log_hits.extend(hits)
        for h in hits:
            if h["bytes"] > 0:
                nonzero_log_hits.append(h)

    result["ocloc_spill_matches"] = log_hits
    result["ocloc_nonzero_spills"] = nonzero_log_hits
    if nonzero_log_hits:
        failures.append(f"ocloc stderr non-zero spill reports: {len(nonzero_log_hits)}")

    result["failures"] = failures
    result["ok"] = not failures
    return (0 if result["ok"] else 1), result


def normalize_isa(text: str) -> List[str]:
    out: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # Strip volatile hex offsets / labels / timestamps emitted by iga64 / ocloc.
        line = re.sub(r"/\*\s*\[[0-9a-fA-F]+\]\s*\*/\s*", "", line)
        line = re.sub(r"^(?:0x)?[0-9a-fA-F]{4,16}:\s+", "", line)
        line = re.sub(r"//\s*(?:file|path|timestamp|compiled)\b.*$", "", line, flags=re.IGNORECASE)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            out.append(line)
    return out


def _zeinfo_resource_summary(report: dict) -> dict:
    spill_map = sorted(
        (e["name"], e["spill_bytes"], e["spill_fill_bytes"])
        for e in report.get("spill_kernels", [])
    )
    return {
        "kernels": report.get("kernels"),
        "spills": report.get("spills"),
        "private_kernels": report.get("private_kernels"),
        "thread_buffer_kernels": report.get("thread_buffer_kernels"),
        "spill_map": spill_map,
    }


def cmd_isa_diff(args: argparse.Namespace) -> Tuple[int, dict]:
    base_lines = normalize_isa(args.baseline.read_text(encoding="utf-8", errors="replace"))
    cand_lines = normalize_isa(args.candidate.read_text(encoding="utf-8", errors="replace"))
    diff = list(
        difflib.unified_diff(
            base_lines,
            cand_lines,
            fromfile=str(args.baseline),
            tofile=str(args.candidate),
            lineterm="",
        )
    )
    identical = not diff
    resources_match: Optional[bool] = None
    resource_detail: Optional[dict] = None
    if args.zeinfo_baseline or args.zeinfo_candidate:
        if not (args.zeinfo_baseline and args.zeinfo_candidate):
            return 1, {"error": "Provide both --zeinfo-baseline and --zeinfo-candidate"}
        r_base = _zeinfo_resource_summary(_load_zeinfo(args.zeinfo_baseline))
        r_cand = _zeinfo_resource_summary(_load_zeinfo(args.zeinfo_candidate))
        resources_match = r_base == r_cand
        resource_detail = {"baseline": r_base, "candidate": r_cand}
    ok = identical and (resources_match is not False)
    return (0 if ok else 1), {
        "ok": ok,
        "identical": identical,
        "baseline_lines": len(base_lines),
        "candidate_lines": len(cand_lines),
        "diff_lines": len(diff),
        "diff_preview": diff[:80],
        "resources_match": resources_match,
        "resources": resource_detail,
    }


# --- Pure-stdlib exact Student-t quantile (via regularized incomplete beta) ---
def _betacf(a: float, b: float, x: float) -> float:
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t * t)
    ib = _betainc(0.5 * df, 0.5, x)
    return 1.0 - 0.5 * ib if t >= 0.0 else 0.5 * ib


def student_t_quantile(p: float, df: int) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    if p < 0.5:
        return -student_t_quantile(1.0 - p, df)
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    lo, hi = 0.0, 1.0
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11 * (1.0 + abs(mid)):
            break
    return 0.5 * (lo + hi)


def _norm_quantile(p: float) -> float:
    # Acklam-free bisection using math.erf (exact to ~1e-12).
    if p < 0.5:
        return -_norm_quantile(1.0 - p)
    lo, hi = 0.0, 1.0
    while 0.5 * (1.0 + math.erf(hi / math.sqrt(2.0))) < p:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _parse_float_list(spec: str) -> List[float]:
    p = Path(spec)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {spec}")
        return [float(x) for x in data]
    return [float(tok.strip()) for tok in spec.split(",") if tok.strip()]


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _std_sample(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def cmd_abba_ci(args: argparse.Namespace) -> Tuple[int, dict]:
    native = _parse_float_list(args.native)
    cand = _parse_float_list(args.candidate)
    if len(native) != len(cand) or len(native) < 2:
        return 1, {"error": "Need equal-length paired native/candidate samples with n >= 2"}
    if any(x <= 0.0 for x in native) or any(x <= 0.0 for x in cand):
        return 1, {"error": "All timings must be strictly positive"}

    n = len(native)
    ratios = [nv / cd for nv, cd in zip(native, cand)]
    logs = [math.log(r) for r in ratios]
    mu_log = _mean(logs)
    s_log = _std_sample(logs)
    se_log = s_log / math.sqrt(n)
    t_crit = student_t_quantile(1.0 - args.alpha, n - 1)
    student_lcb = math.exp(mu_log - t_crit * se_log)
    geom_mean = math.exp(mu_log)
    arith_mean = _mean(ratios)

    rng = random.Random(args.bootstrap_seed)
    boot_means: List[float] = []
    for _ in range(args.bootstrap_iters):
        sample = [logs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(math.exp(_mean(sample)))
    boot_means.sort()
    boot_idx = max(0, min(len(boot_means) - 1, int(math.floor(args.alpha * len(boot_means)))))
    boot_lcb = boot_means[boot_idx]

    aa_info: Optional[dict] = None
    if args.aa_samples:
        aa_raw = Path(args.aa_samples)
        if aa_raw.is_file():
            aa_obj = json.loads(aa_raw.read_text(encoding="utf-8"))
            if aa_obj and isinstance(aa_obj[0], list):
                aa_ratios = [float(pair[0]) / float(pair[1]) for pair in aa_obj]
            else:
                aa_ratios = [float(x) for x in aa_obj]
        else:
            aa_ratios = _parse_float_list(args.aa_samples)
        if len(aa_ratios) < 2 or any(r <= 0.0 for r in aa_ratios):
            return 1, {"error": "Invalid --aa-samples (need >= 2 positive ratios)"}
        sigma_aa = _std_sample([math.log(r) for r in aa_ratios])
        mdd_1s = math.exp(t_crit * sigma_aa / math.sqrt(n)) - 1.0
        delta = abs(math.log(args.threshold))
        z_a = _norm_quantile(1.0 - args.alpha)
        z_b = _norm_quantile(0.80)
        n_req = math.ceil(((z_a + z_b) * sigma_aa / delta) ** 2) if delta > 0 else None
        aa_info = {
            "n_aa": len(aa_ratios),
            "sigma_aa_log": sigma_aa,
            "mdd_one_sided_rel": mdd_1s,
            "n_required_for_threshold_80pct_power": n_req,
        }

    ok = student_lcb >= args.threshold
    if ok:
        verdict = "PASS"
    elif geom_mean >= args.threshold:
        verdict = "INCONCLUSIVE_NOISE"
    else:
        verdict = "FAIL_BELOW_THRESHOLD"

    return (0 if ok else 1), {
        "ok": ok,
        "verdict": verdict,
        "n": n,
        "alpha": args.alpha,
        "threshold": args.threshold,
        "geom_mean_ratio": geom_mean,
        "arith_mean_ratio": arith_mean,
        "log_std": s_log,
        "t_critical": t_crit,
        "student_t_lcb": student_lcb,
        "bootstrap_lcb": boot_lcb,
        "bootstrap_seed": args.bootstrap_seed,
        "aa_calibration": aa_info,
    }


def cmd_g0_validate(args: argparse.Namespace) -> Tuple[int, dict]:
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    errors: List[str] = []

    def req_str(field: str) -> None:
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing or empty string field: {field}")

    req_str("name")
    if not (isinstance(data.get("layout_id"), str) and data["layout_id"].strip()) and not (
        isinstance(data.get("oracle_id"), str) and data["oracle_id"].strip()
    ):
        errors.append("must specify non-empty layout_id or oracle_id")

    mode = data.get("numerics_mode")
    if mode not in ("EXACT", "BOUNDED", "LOSSY"):
        errors.append("numerics_mode must be one of EXACT, BOUNDED, LOSSY")

    req_str("input_domain")
    req_str("tail_policy")

    buckets = data.get("workload_buckets")
    if not isinstance(buckets, list) or not buckets or not all(
        isinstance(b, str) and b.strip() for b in buckets
    ):
        errors.append("workload_buckets must be a non-empty list of non-empty strings")

    for sf in ("temp_device_scratch_bytes", "temp_host_scratch_bytes"):
        val = data.get(sf)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            errors.append(f"{sf} must be a non-negative integer")

    if mode == "EXACT":
        if data.get("reference_arithmetic_bound") is not True:
            errors.append(
                "EXACT mode requires reference_arithmetic_bound=true (must bind to unchanged model reference arithmetic)"
            )
        req_str("oracle_id")
        req_str("nan_policy")
        req_str("fma_policy")
    elif mode == "BOUNDED":
        req_str("oracle_id")
        req_str("task_gate_id")
        for bf in ("rel_l2_bound", "max_abs_bound"):
            val = data.get(bf)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                errors.append(f"BOUNDED mode requires non-negative number {bf}")
        if data.get("called_lossless") is True:
            errors.append("BOUNDED mode must never be labeled lossless (called_lossless=true)")
    elif mode == "LOSSY":
        req_str("oracle_id")
        req_str("act_dtype")
        val = data.get("error_bound")
        if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
            errors.append("LOSSY mode requires non-negative number error_bound")
        if data.get("called_lossless") is True:
            errors.append("LOSSY mode must never be labeled lossless (called_lossless=true)")

    ok = not errors
    return (0 if ok else 1), {
        "ok": ok,
        "manifest": str(args.manifest),
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("env-check", help="Check direct and transitive getenv()/env_*() reads")
    pe.add_argument("paths", nargs="*", help="Optional explicit header paths to check")
    pe.add_argument("--root", type=Path, default=REPO_ROOT / "arcane/include/kernels")
    pe.add_argument("--include-root", type=Path, default=REPO_ROOT / "arcane/include")
    pe.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    pe.add_argument("--no-allowlist", action="store_true")
    pe.add_argument("--strict-allowlist", action="store_true")
    pe.add_argument("--write-allowlist", action="store_true")
    pe.set_defaults(func=cmd_env_check)

    ps = sub.add_parser("spill-check", help="Audit .ze_info and ocloc stderr spill logs")
    ps.add_argument("image", nargs="?", type=Path, help="AOT ELF image or saved zeinfo JSON")
    ps.add_argument("--baseline", type=Path, help="Baseline AOT image or saved zeinfo JSON")
    ps.add_argument("--ocloc-log", type=Path, action="append", default=[], help="ocloc stderr/build log")
    ps.add_argument("--require-zero-all", action="store_true")
    ps.set_defaults(func=cmd_spill_check)

    pi = sub.add_parser("isa-diff", help="Normalized Intel GPU ISA diff (+ optional .ze_info check)")
    pi.add_argument("baseline", type=Path)
    pi.add_argument("candidate", type=Path)
    pi.add_argument("--zeinfo-baseline", type=Path)
    pi.add_argument("--zeinfo-candidate", type=Path)
    pi.set_defaults(func=cmd_isa_diff)

    pa = sub.add_parser("abba-ci", help="Paired native/candidate one-sided CI gate")
    pa.add_argument("--native", required=True, help="Comma-separated timings or JSON list path")
    pa.add_argument("--candidate", required=True, help="Comma-separated timings or JSON list path")
    pa.add_argument("--threshold", type=float, default=0.99)
    pa.add_argument("--alpha", type=float, default=0.05)
    pa.add_argument("--aa-samples", help="Optional A/A ratios (or 2-col pairs) for MDD/power sizing")
    pa.add_argument("--bootstrap-seed", type=int, default=20261227)
    pa.add_argument("--bootstrap-iters", type=int, default=2000)
    pa.set_defaults(func=cmd_abba_ci)

    pg = sub.add_parser("g0-validate", help="Validate a G0 contract manifest JSON")
    pg.add_argument("manifest", type=Path)
    pg.set_defaults(func=cmd_g0_validate)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    code, payload = args.func(args)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
