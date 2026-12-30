# SPDX-License-Identifier: Apache-2.0
"""Intel Xe offline profile and compatibility flags."""
from pathlib import Path
import re
from ...headers import cmd_env_check
from .contracts import cmd_g0_validate
from .gates import cmd_isa_diff, cmd_spill_check


def _generic_env_check(args):
    if args.include_root is None and args.root is None:
        raise ValueError("env-check requires --root or --include-root")
    if args.include_root is None:
        args.include_root = args.root
    if args.root is None:
        args.root = args.include_root
    if args.default_include is None:
        args.default_include = args.include_root
    return cmd_env_check(args)


def register(sub, root):
    p = sub.add_parser("env-check", help="Audit header dependencies and mutable state")
    p.add_argument("paths", nargs="*", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--include-root", type=Path)
    p.add_argument("--allowlist", type=Path)
    p.add_argument("--mutable-allowlist", "--mutable-state-allowlist", dest="mutable_allowlist",
                   type=Path)
    p.add_argument("--no-allowlist", action="store_true")
    p.add_argument("--strict-allowlist", action="store_true")
    p.add_argument("--check-mutable-all", action="store_true")
    p.set_defaults(func=_generic_env_check, repo_root=root, source_dir=None,
                   default_include=None, env_exceptions=None,
                   state_exceptions=None, include_dirs=())

    p = sub.add_parser("spill-check", help="Audit AOT images and compiler logs")
    p.add_argument("image", nargs="?", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--ocloc-log", type=Path, action="append", default=[])
    p.add_argument("--ocloc-exit", type=int)
    p.add_argument("--require-zero-all", action="store_true")
    p.set_defaults(func=cmd_spill_check)

    p = sub.add_parser("isa-diff", help="Compare normalized disassembly and execution metadata")
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    for side in ("baseline", "candidate"):
        p.add_argument("--zeinfo-" + side, type=Path)
        p.add_argument("--summary-" + side, type=Path, help="Additional launch metadata")
    p.set_defaults(func=cmd_isa_diff)

    p = sub.add_parser("g0-validate", help="Validate a manifest or discover every G0 manifest")
    p.add_argument("manifest", type=Path, nargs="?")
    p.add_argument("--all", action="store_true")
    p.add_argument("--layouts", type=Path)
    p.add_argument("--oracles", type=Path)
    p.set_defaults(func=cmd_g0_validate, default_root=root, conformance=False)


def probe(blob, exit_code=None):
    """Scan only data. Spills and invalid SIMD fail; scratch-only usage warns."""
    from .diagnostics import check_log, parse_ocloc_log
    from .zeinfo import sections, _inventory_kernels
    unsupported = 5, dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"))
    if isinstance(exit_code, bool) or (exit_code is not None and type(exit_code) is not int):
        return 5, dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"),
                       error="exit_code must be an integer or None, not bool")
    if exit_code is not None and exit_code != 0:
        return 1, dict(status="fail", spill_bytes=dict(value=None, status="unsupported"),
                       spills=0, scratch_warnings=0,
                       error=f"non-zero compiler exit code {exit_code}")
    if blob[:4] in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03"):
        return unsupported
    extra_hits = []
    if b"\x7fELF" in blob:
        # A host ELF may contain embedded EM_INTELGT images. Malformed
        # device sections still raise, while host-only binaries are unsupported.
        rows = [row for i, section in enumerate(sections(blob)) for row in _inventory_kernels(section, i)]
        if not rows:
            return unsupported
    elif b"\0" in blob:
        return unsupported
    else:
        try:
            text = blob.decode("utf-8")
        except UnicodeDecodeError:
            return 5, dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"),
                           error="invalid UTF-8 in text artifact")
        if re.search(r"(?m)^kernels:[ \t]*\r?$", text) and "execution_env:" in text:
            rows = _inventory_kernels(blob, 0)
            # Scan lines outside YAML spill fields so appended diagnostics without `...` are caught once.
            non_yaml_spill = "\n".join(
                ln for ln in text.splitlines()
                if not re.match(r"^\s+(?:spill(?:_mem(?:ory)?)?_size|spill_fill(?:_bytes)?)\s*:", ln)
            )
            extra_hits = [h for h in parse_ocloc_log(non_yaml_spill, "artifact") if h["bytes"] > 0]
        else:
            hits = parse_ocloc_log(text, "artifact")
            error = check_log(text, exit_code)
            spill_hits = [h for h in hits if h["bytes"] > 0]
            bad = bool(error or spill_hits)
            row = dict(status="fail" if bad else "pass", spills=len(spill_hits), scratch_warnings=0,
                       diagnostics=hits, error=error)
            return int(bad), row
    spill_rows, simd_bad_rows, warn_rows = [], [], []
    for row in rows:
        spilling = bool((row.get("spill_bytes") or 0) > 0 or (row.get("spill_fill_bytes") or 0) > 0)
        simd_val = row.get("simd_size")
        bad_simd = type(simd_val) is not int or simd_val not in (8, 16, 32)
        warning = bool(row.get("scratch_bytes") or row.get("private_bytes") or row.get("thread_buffer"))
        if spilling or bad_simd:
            row["status"] = "fail"
            if spilling:
                spill_rows.append(row)
            if bad_simd:
                simd_bad_rows.append(row)
        elif warning:
            row["status"] = "warn"
            warn_rows.append(row)
        else:
            row["status"] = "pass"
    violating = len({id(r) for r in spill_rows + simd_bad_rows}) + len(extra_hits)
    code = int(bool(violating))
    status = "fail" if code else ("warn" if warn_rows else "pass")
    result = dict(status=status, variants=rows, violations=violating,
                  kernel_count=len(rows), spills=len(spill_rows) + len(extra_hits),
                  scratch_warnings=len(warn_rows))
    if extra_hits:
        result["diagnostics"] = extra_hits
    if code:
        reasons = []
        if spill_rows or extra_hits:
            reasons.append("register spill detected")
        if simd_bad_rows:
            reasons.append("invalid simd_size detected")
        result["error"] = "; ".join(reasons)
    return code, result


def demo_spill():
    prefix = b"kernels:\n  - name: demo\n    execution_env:\n      simd_size: 16\n"
    return probe(prefix)[0] == 0 and probe(prefix + b"      spill_size: 4\n")[0] == 1
