#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check portable source, schemas, specifications and per-path licensing."""
import argparse
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
POLICY = json.loads((HERE / "bindings/lint_policy.json").read_text(encoding="utf-8"))
SOURCE = Path("tools/ikc")
SPEC = Path("spec/ikc")
LICENSE = "Apache-2.0"
SPEC_INVENTORY_EXEMPT = frozenset({
    "header_triage_phase0a.json",
    "header_triage_phase0a.md",
    "roster_12_families_v0.json",
    "roster_12_families_v0.md",
    "baselines_phase0c_v0.json",
})


def _token(word):
    left = r"(?<!\w)" if not word.startswith(".") else ""
    right = r"(?!\w)" if not word.endswith("_") else ""
    return left + re.escape(word) + right


BANNED = re.compile("|".join(map(_token, POLICY["tokens"])), re.I)
SPDX = re.compile(r"^\s*(?:#|//|/\*)\s*SPDX-License-Identifier:\s*(.+?)\s*(?:\*/)?\s*$")


def core_errors(root):
    errors = []
    for tree in (SOURCE, SPEC):
        for path in sorted((root / tree).rglob("*")):
            if path.suffix.lower() not in {".py", ".md", ".json", ".yaml", ".yml", ".rst", ".txt"}:
                continue
            parts = path.relative_to(root / tree).parts
            if parts[0] == "bindings" or (parts[0] == "profiles" and len(parts) >= 3):
                continue
            # Inventory receipts describe implementations and are outside the Core specification.
            if tree == SPEC and len(parts) == 1 and path.name in SPEC_INVENTORY_EXEMPT:
                continue
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for hit in BANNED.finditer(line):
                    errors.append(f"{path.relative_to(root)}:{i} prohibited token {hit[0]!r}")
    return errors


def license_errors(root, targets=None):
    """Always check package sources. Targets map additional relative paths to expressions."""
    checks = dict(POLICY["licenses"] if targets is None else targets)
    sources = sorted((root / SOURCE).rglob("*.py"))
    if not sources:
        return [f"no Python sources under {SOURCE}"]
    checks.update((str(p.relative_to(root)), LICENSE) for p in sources)
    errors = []
    for name, license_id in checks.items():
        path = root / name
        if not path.is_file():
            errors.append(f"{name} missing license target")
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines and lines[0].startswith("#!"):
            lines = lines[1:]
        match = SPDX.fullmatch(lines[0]) if lines else None
        if not match or match[1] != license_id:
            errors.append(f"{name} expected SPDX-License-Identifier: {license_id}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[1])
    parser.add_argument("--targets", type=Path, help="JSON path-to-license map for additional sources")
    args = parser.parse_args(argv)
    targets = json.loads(args.targets.read_text(encoding="utf-8")) if args.targets else None
    errors = core_errors(args.root) + license_errors(args.root, targets)
    for error in errors:
        print(error)
    print(f"Core and license lint found {len(errors)} errors")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
