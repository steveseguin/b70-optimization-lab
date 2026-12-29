# SPDX-License-Identifier: Apache-2.0
"""Intel Xe offline profile and compatibility flags."""
from pathlib import Path
import re
from ...headers import cmd_env_check
from .contracts import cmd_g0_validate
from .gates import cmd_isa_diff, cmd_spill_check


def register(sub, root):
    inc = root / "arcane/include"
    tests = root / "arcane/tests"
    p = sub.add_parser("env-check", help="Audit header dependencies and mutable state")
    p.add_argument("paths", nargs="*", type=Path)
    p.add_argument("--root", type=Path, default=inc / "kernels")
    p.add_argument("--include-root", type=Path, default=inc)
    p.add_argument("--allowlist", type=Path)
    p.add_argument("--mutable-allowlist", "--mutable-state-allowlist", dest="mutable_allowlist",
                   type=Path)
    p.add_argument("--no-allowlist", action="store_true")
    p.add_argument("--strict-allowlist", action="store_true")
    p.add_argument("--check-mutable-all", action="store_true")
    p.set_defaults(func=cmd_env_check, repo_root=root, source_dir="arcane",
                   default_include=inc, env_exceptions=tests / "kernel_gate_env_allowlist.json",
                   state_exceptions=tests / "kernel_gate_mutable_state_allowlist.json",
                   include_dirs=("runtime", "loaders", "kernels/dpas", "kernels/moe", "kernels/attention",
                                 "kernels/ssm", "kernels/norm_hc", "kernels/quant", "kernels/sampling"))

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
    """Scan only data. Never run the supplied binary or invoke a compiler."""
    from .diagnostics import check_log, parse_ocloc_log
    from .zeinfo import sections, _inventory_kernels
    unsupported = 5, dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"))
    if blob[:4] in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03"):
        return unsupported
    if b"\x7fELF" in blob:
        # A host ELF may contain embedded EM_INTELGT images. Malformed
        # device sections still raise, while host-only binaries are unsupported.
        rows = [row for i, section in enumerate(sections(blob)) for row in _inventory_kernels(section, i)]
        if not rows:
            return unsupported
    elif re.search(rb"(?m)^kernels:[ \t]*\r?$", blob) and b"execution_env:" in blob:
        rows = _inventory_kernels(blob, 0)
    elif b"\0" in blob:
        return unsupported
    else:
        text = blob.decode("utf-8")
        hits = parse_ocloc_log(text, "artifact")
        error = check_log(text, exit_code)
        bad = bool(error or any(h["bytes"] for h in hits))
        return int(bad), dict(status="fail" if bad else "pass", diagnostics=hits, error=error)
    bad = [row for row in rows if not row["simd_size"] or row["thread_buffer"] or
           any(row[key] for key in ("spill_bytes", "spill_fill_bytes", "private_bytes"))]
    return int(bool(bad)), dict(status="fail" if bad else "pass", variants=rows, violations=len(bad))


def demo_spill():
    prefix = b"kernels:\n  - name: demo\n    execution_env:\n      simd_size: 16\n"
    return probe(prefix)[0] == 0 and probe(prefix + b"      spill_size: 4\n")[0] == 1
