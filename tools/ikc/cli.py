# SPDX-License-Identifier: Apache-2.0
"""Inference Kernel Contract offline conformance tools."""
import argparse
from importlib import import_module, resources
import json
from pathlib import Path

from . import layouts, oracles, timing


def profiles():
    manifests = {}
    for child in resources.files(__package__ + ".profiles").iterdir():
        manifest = child.joinpath("profile.json")
        if child.is_dir() and manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if data["profile_id"] != child.name:
                raise ValueError(f"profile ID mismatch in {manifest}")
            if "default" in data and not isinstance(data["default"], bool):
                raise ValueError(f"profile 'default' must be a boolean in {manifest}")
            manifests[child.name] = data
    return dict(sorted(manifests.items()))


def default_profile(available):
    flagged = [k for k, v in available.items() if v.get("default") is True]
    if len(flagged) > 1:
        raise ValueError(f"multiple default profiles declared: {', '.join(flagged)}")
    return flagged[0] if flagged else (next(iter(available)) if len(available) == 1 else None)


def profile(name):
    return import_module(f"{__package__}.profiles.{name}")


def build_parser(root=None):
    from .offline import check, cmd_compare, cmd_plan, report, scan, verify

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    available = profiles()
    default = default_profile(available)
    for name, data in available.items():
        if data.get("register_gates"):
            profile(name).register(sub, root or Path.cwd())
    timing.register(sub)
    layouts.register_check_layout(sub)
    oracles.register_check_oracle(sub)

    def command(name, handler):
        p = sub.add_parser(name, help=handler.__doc__)
        p.set_defaults(func=handler)
        if name in ("check", "scan"):
            p.add_argument("--profile", choices=available, default=default,
                           help=", ".join(f"{k} ({v.get('description', k)})" for k, v in available.items()))
        return p

    def add_reporting_args(p):
        p.add_argument("--sarif", metavar="FILE_OR_DASH",
                       help="Write SARIF 2.1.0 report to file or '-' for stdout")
        p.add_argument("--badge", metavar="FILE_OR_DASH",
                       help="Write status badge JSON or SVG to file or '-' for stdout")
        p.add_argument("--badge-format", choices=("json", "svg"),
                       help="Override badge format (default: svg for .svg, else json)")

    p = command("scan", scan)
    p.add_argument("artifact", nargs="?", type=Path,
                   help="Compiled binary, metadata, or build log file to inspect")
    p.add_argument("--log", dest="log_file", metavar="FILE_OR_DASH",
                   help="Raw compiler build log file to inspect, or '-' to read from stdin")
    p.add_argument("--exit-code", type=int)
    p.add_argument("--json", action="store_true", help="Print full structured JSON report")
    add_reporting_args(p)
    p = command("check", check)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--static", type=Path, metavar="MANIFEST_OR_DIR")
    p.add_argument("--layouts", type=Path)
    p.add_argument("--oracles", type=Path)
    add_reporting_args(p)
    p = command("verify", verify)
    p.add_argument("receipt", nargs="?", type=Path,
                   help="Timing receipt JSON to recompute (omit when using --cmd)")
    p.add_argument("--plan-sha256", help="Independently pinned digest of the preregistered plan")
    p.add_argument("--cmd", dest="cmd_external", metavar="CMD",
                   help="External runner to verify against all built-in layouts and numerical oracles")
    p.add_argument("--timeout", type=int, default=60,
                   help="Per-vector / per-case subprocess timeout in seconds (with --cmd)")
    p.add_argument("--json", action="store_true",
                   help="Print full structured JSON report (with --cmd)")
    add_reporting_args(p)

    p = command("report", report)
    p.add_argument("receipt", type=Path)
    p.add_argument("--plan-sha256", help="Independently pinned digest of the preregistered plan")
    p.add_argument("--md", action="store_true")

    p = sub.add_parser("plan", help=cmd_plan.__doc__)
    p.set_defaults(func=cmd_plan)
    p.add_argument("--host-id")
    p.add_argument("--driver-version")
    p.add_argument("--compiler-version")
    p.add_argument("--oracle-id")
    p.add_argument("--profile-id", "--profile", dest="profile_id")
    baseline = p.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-artifact", type=Path, help="Baseline binary/log hashed into the plan")
    baseline.add_argument("--baseline-sha256", help="Precomputed baseline artifact SHA-256")
    p.add_argument("--buckets", help="Comma-separated bucket names (or JSON list)")
    p.add_argument("--aa-samples", help="A/A ratio JSON (or CSV ratios), or path to a JSON file")
    p.add_argument("--max-n-pairs", type=int)
    p.add_argument("--order-seed", type=int)
    p.add_argument("--out", type=Path, help="Write the preregistered plan JSON to this path")
    p.add_argument("--validate", type=Path, metavar="PLAN_JSON", help="Validate an existing plan JSON")

    p = sub.add_parser("compare", help=cmd_compare.__doc__)
    p.set_defaults(func=cmd_compare)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--json", action="store_true", help="Print full JSON comparison")
    p.add_argument("--md", action="store_true", help="Print Markdown comparison table")
    add_reporting_args(p)
    return parser


def emit_result(args, code, result):
    if getattr(args, "sarif", None) is not None or getattr(args, "badge", None) is not None:
        from . import reporting
        sarif_target = getattr(args, "sarif", None)
        sarif_emitted = bool(getattr(args, "_sarif_emitted", False))
        badge_target = getattr(args, "badge", None)
        badge_fmt = getattr(args, "badge_format", None)
        if str(sarif_target) == "-" and str(badge_target) == "-":
            raise ValueError("cannot write both --sarif and --badge to stdout ('-')")
        cmd = getattr(args, "cmd", None)
        uri = reporting.default_source_uri(args)
        if sarif_target is not None and str(sarif_target) != "-" and not sarif_emitted:
            reporting.write_sarif(sarif_target, cmd, code, result, source_uri=uri, args=args)
        if badge_target is not None and str(badge_target) != "-":
            reporting.write_badge(badge_target, cmd, code, result, badge_format=badge_fmt)
        if str(sarif_target) == "-":
            if sarif_emitted:
                print(result, end="" if str(result).endswith("\n") else "\n")
            else:
                print(reporting.format_sarif(cmd, code, result, source_uri=uri, args=args), end="")
            return
        if str(badge_target) == "-":
            fmt = reporting.resolve_badge_format(badge_target, badge_fmt)
            print(reporting.format_badge(cmd, code, result, badge_format=fmt), end="")
            return
    if getattr(args, "_sarif_emitted", False) and result == "":
        return
    if getattr(args, "cmd", None) == "scan" and not getattr(args, "json", False):
        from .offline import format_scan
        source_label = getattr(args, "artifact", None)
        if source_label is None:
            log_file = getattr(args, "log_file", None)
            source_label = "stdin" if log_file == "-" else log_file
        print(format_scan(code, result, source_label))
    elif (getattr(args, "cmd", None) == "check-oracle"
          and not getattr(args, "json", False)
          and not getattr(args, "list", False)):
        print(oracles.format_check_oracle(code, result))
    elif (getattr(args, "cmd", None) == "verify"
          and getattr(args, "cmd_external", None) is not None
          and not getattr(args, "json", False)):
        from .offline import format_verify_cmd
        print(format_verify_cmd(code, result))
    else:
        print(result if isinstance(result, str) else json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def main(argv=None, root=None):
    parser = build_parser(root)
    args = parser.parse_args(argv)
    if str(getattr(args, "sarif", None)) == "-" and str(getattr(args, "badge", None)) == "-":
        parser.error("cannot write both --sarif and --badge to stdout ('-')")
    code, result = args.func(args)
    emit_result(args, code, result)
    return code
