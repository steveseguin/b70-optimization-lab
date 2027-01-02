# SPDX-License-Identifier: Apache-2.0
"""Intel Xe offline profile and compatibility flags."""
from pathlib import Path
import re
from ...headers import cmd_env_check
from .contracts import cmd_g0_validate
from .gates import cmd_isa_diff, cmd_spill_check
from .ikc_init import add_arguments as add_init_args, cmd_init
from .numerics import add_arguments as add_audit_pack_args, cmd_audit_pack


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

    p = sub.add_parser(
        "audit-pack",
        aliases=["audit-numerics"],
        help="Audit packs, .ze_info reports, SPIR-V, logs, manifests, and headers (XE2001-XE2006 + IKC006-IKC007 + NUM001-NUM006)",
    )
    add_audit_pack_args(p)
    p.set_defaults(func=cmd_audit_pack)

    p = sub.add_parser(
        "init",
        aliases=["init-pack"],
        help="Safely scaffold a minimal MIT-0 IKC v2 kernel pack",
    )
    add_init_args(p)
    p.set_defaults(func=cmd_init)


_ZEINFO_TOP_RE = re.compile(
    r"^(?:version|kernels|functions|global_host_access_table|"
    r"kernels?_misc_info|strings|user_attributes|l1_cache_policy|"
    r"global_variables|external_functions|export_functions|"
    r"program_scope_global_variables|kernel_cost_info|module_cost_info):(?:[ \t].*)?$"
)


def _trailing_non_yaml_lines(text):
    """Return lines outside recognized top-level .ze_info YAML sections."""
    in_yaml = False
    trailing = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "---":
            in_yaml = True
            continue
        if stripped == "...":
            in_yaml = False
            continue
        if not raw[0].isspace():
            if _ZEINFO_TOP_RE.match(raw):
                in_yaml = True
            else:
                in_yaml = False
                trailing.append(raw)
        elif not in_yaml:
            trailing.append(raw)
    return trailing


def _probe_compiler_log(text, exit_code=None, source="log"):
    from .diagnostics import check_log, parse_compiler_log

    diagnostics, kernels = parse_compiler_log(text, source)
    error = check_log(text, exit_code)
    spill_hits = [h for h in diagnostics if h.get("kind") == "spill" and (h.get("bytes") or 0) > 0]
    scratch_hits = [h for h in diagnostics if h.get("kind") == "scratch" and (h.get("scratch_bytes") or 0) > 0]

    for k in kernels:
        if (k.get("spill_bytes") or 0) > 0:
            k["status"] = "fail"
        elif (k.get("scratch_bytes") or 0) > 0:
            k["status"] = "warn"
        else:
            k["status"] = "pass"

    bad = bool(error or spill_hits)
    scratch_warns = sum(1 for k in kernels if k["status"] == "warn") if kernels else len(scratch_hits)
    status = "fail" if bad else ("warn" if scratch_warns else "pass")
    row = dict(
        status=status,
        spills=len(spill_hits),
        scratch_warnings=scratch_warns,
        diagnostics=diagnostics,
    )
    if kernels:
        row["kernels"] = kernels
        row["kernel_count"] = len(kernels)
    if error:
        row["error"] = error
    elif spill_hits:
        row["error"] = "register spill detected"
    return int(bad), row


def probe_log(blob, exit_code=None):
    """Scan a raw ocloc or icpx compiler build log (fail-closed on spills, errors, or missing sentinel)."""
    if isinstance(exit_code, bool) or (exit_code is not None and type(exit_code) is not int):
        return 5, dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"),
                       error="exit_code must be an integer or None, not bool")
    if exit_code is not None and exit_code != 0:
        return 1, dict(status="fail", spill_bytes=dict(value=None, status="unsupported"),
                       spills=0, scratch_warnings=0,
                       error=f"non-zero compiler exit code {exit_code}")
    if blob[:4] in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03") or b"\x7fELF" in blob or b"\0" in blob:
        return 5, dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"),
                       error="binary artifact passed to --log; pass a text compiler build log")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        return 5, dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"),
                       error="invalid UTF-8 in compiler log")
    return _probe_compiler_log(text, exit_code, source="log")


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
    compiler_error = None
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
            trailing = _trailing_non_yaml_lines(text)
            if trailing:
                trailing_text = "\n".join(trailing)
                extra_hits = [h for h in parse_ocloc_log(trailing_text, "artifact") if h["bytes"] > 0]
                diag_err = check_log(trailing_text, 0)
                if diag_err:
                    # Keep positive numeric spills distinct from non-spill compiler failures.
                    if not extra_hits or any(
                        check_log(ln, 0) and not any(h["bytes"] > 0 for h in parse_ocloc_log(ln, "artifact"))
                        for ln in trailing
                    ):
                        compiler_error = diag_err
                else:
                    # Fail closed on unrecognized trailing lines outside YAML metadata unless
                    # every trailing line is an explicit benign ocloc success or 0-spill line.
                    for ln in trailing:
                        if check_log(ln, None) is not None and not parse_ocloc_log(ln, "artifact"):
                            compiler_error = "ambiguous or malformed trailing diagnostic in .ze_info artifact"
                            break
        else:
            return _probe_compiler_log(text, exit_code, source="artifact")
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
    code = int(bool(violating or compiler_error))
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
        if compiler_error:
            reasons.append(compiler_error)
        result["error"] = "; ".join(reasons)
    return code, result


def demo_spill():
    prefix = b"kernels:\n  - name: demo\n    execution_env:\n      simd_size: 16\n"
    return probe(prefix)[0] == 0 and probe(prefix + b"      spill_size: 4\n")[0] == 1
