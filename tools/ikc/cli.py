# SPDX-License-Identifier: Apache-2.0
"""Inference Kernel Contract offline conformance tools."""
import argparse
from importlib import import_module, resources
import json
from pathlib import Path

from . import timing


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
    from .offline import check, report, scan, verify

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    available = profiles()
    default = default_profile(available)
    for name, data in available.items():
        if data.get("register_gates"):
            profile(name).register(sub, root or Path.cwd())
    timing.register(sub)

    def command(name, handler):
        p = sub.add_parser(name, help=handler.__doc__)
        p.set_defaults(func=handler)
        if name in ("check", "scan"):
            p.add_argument("--profile", choices=available, default=default,
                           help=", ".join(f"{k} ({v.get('description', k)})" for k, v in available.items()))
        return p

    p = command("scan", scan)
    p.add_argument("artifact", type=Path)
    p.add_argument("--sarif", type=Path)
    p.add_argument("--exit-code", type=int)
    p = command("check", check)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--static", type=Path, metavar="MANIFEST_OR_DIR")
    p.add_argument("--layouts", type=Path)
    p.add_argument("--oracles", type=Path)
    for name, handler in (("verify", verify), ("report", report)):
        p = command(name, handler)
        p.add_argument("receipt", type=Path)
        p.add_argument("--plan-sha256", help="Independently pinned digest of the preregistered plan")
        if name == "report":
            p.add_argument("--md", action="store_true")
    return parser


def main(argv=None, root=None):
    args = build_parser(root).parse_args(argv)
    code, result = args.func(args)
    print(result if isinstance(result, str) else json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return code
