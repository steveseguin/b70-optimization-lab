#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bundle the offline CLI and its profiles into an executable Python archive."""
import argparse
from pathlib import Path
import zipfile


def build(output):
    root = Path(__file__).resolve().parent
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        stream.write(b"#!/usr/bin/env python3\n")
        with zipfile.ZipFile(stream, "w") as bundle:
            for path in sorted(root.rglob("*")):
                if path.suffix not in (".py", ".json", ".bin") or path.name in ("lint_core.py", "build_pyz.py"):
                    continue
                relative = path.relative_to(root)
                if relative.parts[0] == "bindings":
                    continue
                name = "__main__.py" if str(relative) == "__main__.py" else "ikc/" + relative.as_posix()
                bundle.writestr(zipfile.ZipInfo(name), path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    output.chmod(output.stat().st_mode | 0o111)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
